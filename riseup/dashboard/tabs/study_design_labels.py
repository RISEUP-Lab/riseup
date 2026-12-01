"""Study design ▸ the labels: the label files on the dataset, and a new one, made from a participants column or the
user's own file.

**It renders; it decides nothing.** What each file holds, which columns a file can be
made from (each named with its kind, :func:`riseup.viz.views.model.label_column_option`, those of
the kind the analysis reads first, :func:`~riseup.viz.views.model.label_column_order`), what
the form still needs (:func:`~riseup.viz.views.model.new_label_file_needs`; "Still to choose"
is the study's line alone), the kinds of label a column allows (:func:`riseup.viz.views.model.label_kinds`),
what each label may describe (:func:`~riseup.viz.views.model.label_modes`), the name and
description pre-filled from the column (:func:`~riseup.viz.views.model.prefilled`) and the
command are :mod:`riseup.viz.views.model`'s; cutting a number into ranges is
``outcomes.labels.parse_bands``'s, the one definition (the runner's ``--bands``), which
reads the ranges the user types and says what each one holds. The form runs top-down: the column, the kind of label it allows, what each label
describes, the name, the description. The runner keeps ``--qualifier``; the page no
longer offers it. The command is checked with the runner's own ``--dry-run``, whose exact
counts per category are shown before anything is written, and the file is written by
``riseup.run.labels`` launched through ``dashboard.jobs``
(:func:`riseup.dashboard.pane.run_short`). Once it is written, the form says so in place of the check's counts
(:func:`take_written` drops what the check said and a ticked *Replace*), and the tab chooses the new file as the
study's where the analysis can use it (``tabs.study_design._answer_outcome``). The thresholds of a range are the user's:
nothing is pre-filled. **On a governed root the page shows the command and writes
nothing**.

A label file the user wrote is added the same way, as ⑤ freezes a split file: the command is
``riseup.run.labels --from-file`` (:func:`riseup.viz.views.model.labels_file_argv`), which reads a csv, tsv or
parquet file kept anywhere, tells its mode and kind from its columns and checks it as a made one is checked; its
``--dry-run`` reports the rows and people per category, or the numbers' range, and **Add this label file** is offered
for exactly the command checked, on a local root only. What such a file holds is said in a popover
(``viz.views.model.OWN_LABEL_FILE_WORDS``); a file in ``labels/`` that the catalogue does not list is listed with
words saying how to add it (``viz.views.model.UNCATALOGUED_WORDS``).
"""

from __future__ import annotations

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import pane
from riseup.preprocessing.io import paths
from riseup.preprocessing.outcomes import labels as labels_io
from riseup.viz import docs
from riseup.viz.views import model as model_view
from riseup.viz.words import example_path, plural

PREFIX = "riseup.design"
_KEY = f"{PREFIX}.labels"
RUNNER = model_view.LABELS_RUNNER

#: The two ways to a new label file.
_MAKE, _FILE = "make", "file"
_WAYS = {_MAKE: "Make a label file from a column", _FILE: "Use your own file"}


def _k(name: str, root: str) -> str:
    return pane.choice(PREFIX, f"{_KEY}.{name}.{root}")


def _b(name: str, root: str) -> str:
    return f"{_KEY}.do.{name}.{root}"


def _written_key(root: str) -> str:
    """Where the name of the label file last written from this page is kept, for this session (no widget's key)."""
    return f"{_KEY}::written.{root}"


def _pending_key(root: str) -> str:
    """Where the name of a label file just written waits for the next run (:func:`take_written`)."""
    return f"{_KEY}::just_written.{root}"


def _check_keys(root: str) -> tuple[str, str]:
    """Where each form keeps what its last check said (``pane.check``): the maker's, then the user's own file's."""
    return f"{_KEY}.checked.{root}", f"{_KEY}.file_checked.{root}"


def _write(root: str, argv: list[str], name: str) -> None:
    """Write the label file ``name`` with the command checked, and, once it is written, leave its name for the next
    run (:func:`take_written`). A command not started keeps its message on the page (no rerun)."""
    record = pane.run_short(root, RUNNER, argv)
    if record is None:
        return
    if pane.wrote(record):
        st.session_state[_pending_key(root)] = name
    st.rerun()


def take_written(root: str) -> str | None:
    """The name of the label file written on the last run, once; ``None`` otherwise. Call it before the tab's
    widgets are drawn.

    What the forms kept for the command now run is dropped with it: what the check said (its counts would stay
    under the outcome, and a file's "a label file of this name exists" with them) and a ticked *Replace* (the
    file it replaced is the one just written)."""
    name = st.session_state.pop(_pending_key(root), None)
    if name is None:
        return None
    st.session_state[_written_key(root)] = name
    for key in _check_keys(root):
        st.session_state.pop(key, None)
    for key in (_k("replace", root), _k("file.replace", root)):
        if st.session_state.get(key):
            st.session_state[key] = False
    return name


def _is_written(root: str, name: str, *, exists: bool, replace: bool) -> bool:
    """Whether the form still shows the label file it has just written (the same name, *Replace* not ticked): it
    then says so and asks nothing more, where a file found under that name is told to take another."""
    if not (exists and not replace and st.session_state.get(_written_key(root)) == name):
        return False
    st.success(f"The label file `{name}` is written; it is listed above.", icon="✅")
    st.caption("To make another, change the name. To write this one again, tick *Replace*.")
    return True


def render_files(files: tuple[model_view.LabelFile, ...]) -> None:
    """The label files on the dataset, each with its categories and exact counts."""
    if not files:
        st.markdown("None yet. Make one below, from a column of the participants file.")
        return
    for f in files:
        if f.uncatalogued:
            with st.expander(f"⚠️ `{f.name}`: not added yet"):
                st.info(f.problem, icon=":material/upload_file:")
            continue
        if f.problem:
            with st.expander(f"⚠️ `{f.name}`: cannot be read as it stands"):
                st.warning(f.problem)
            continue
        what = model_view.MODE_WORDS.get(f.mode or "", f.mode)
        n = len(f.states)
        kind = ("a number per recording session" if f.kind == "value" else
                f"{n} {'category' if n == 1 else 'categories'}")
        with st.expander(f"`{f.name}`: {what}, {kind}, {f.n_participants:,} people"):
            st.markdown(f"**Made** {f.made}." + (f"  \n**Description** {f.description}" if f.description else ""))
            if f.kind == "value":
                st.markdown(f"**Numbers** {f.values}, over {f.n_rows:,} rows.")
            else:
                st.dataframe([{"category": s.state, "means": s.description or "", "rows": s.n_rows,
                               "people": s.n_participants} for s in f.states], hide_index=True, width="stretch")


def render_new(root: str, filesystem, files: tuple[model_view.LabelFile, ...], *, analysis: str | None = None) -> None:
    """A new label file: made from a column here, or the user's own file added (what one holds, in a popover).

    ``analysis`` is the analysis chosen in ①, whose kind of label a numeric column preselects."""
    st.markdown("**A new label file**")
    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        way = st.radio("A new label file", list(_WAYS), key=_k("way", root), horizontal=True, format_func=_WAYS.get,
                       label_visibility="collapsed")
    with right:
        with st.popover("Bring your own label file", icon=":material/upload_file:"):
            st.markdown(model_view.OWN_LABEL_FILE_WORDS)
            more = docs.markdown_link(model_view.LABEL_FILES_PAGE, "Label files, in full")
            if more:
                st.markdown(more + ".")
            st.button("Check again", key=_b("reread", root), on_click=cache.forget_root, args=(root,),
                      help="Read the dataset's label files again, after you have changed its labels folder.")
    if way == _FILE:
        render_file(root, filesystem, files)
    else:
        render_make(root, filesystem, files, analysis=analysis)


def render_file(root: str, filesystem, files: tuple[model_view.LabelFile, ...]) -> None:
    """Add the user's own label file: composed, checked by the runner's dry run (what it would write), then added."""
    st.caption("Your file holds a label, a category or a number, for each person or recording session. RISE UP "
               "checks it as it checks a label file made here, then adds it to this dataset.")
    c1, c2 = st.columns(2)
    with c1:
        path = paths.typed_path(st.text_input(
            "Your file", key=_k("file.path", root), placeholder=f"for example: {example_path('data', 'my_labels.csv')}",
            help="The full path to a csv, tsv or parquet file on this computer. A file already in "
                 "this dataset's labels folder is added where it is."))
    with c2:
        name = st.text_input("Name of the label file", key=_k("file.name", root), placeholder="for example: condition",
                             help="It becomes labels/<name>.parquet: letters, digits, '.', '_' or '-'.").strip()
    description = st.text_input("Description (optional)", key=_k("file.description", root),
                                help="Shown next to the label file's name wherever it is listed.").strip()
    exists = name in {f.name for f in files}
    replace = st.checkbox("Replace the label file of this name", key=_k("file.replace", root)) if exists else False
    if name and _is_written(root, name, exists=exists, replace=replace):
        return
    missing = [what for what, value in (("your file", path), ("a name", name)) if not value]
    if missing:
        st.caption(model_view.new_label_file_needs(missing))
        return
    argv = model_view.labels_file_argv(root, labelling=name, path=path, description=description or None,
                                       overwrite=replace)
    if pane.show_command(RUNNER, argv):
        return
    check_key = _check_keys(root)[1]
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Check the file", key=_b("file.check", root), help="Reads the file and checks it as adding it "
                     "would, and shows what it would write. Writes nothing."):
            pane.check(RUNNER, argv, check_key)
    done = pane.checked(argv, check_key)
    outcome = (done.outcome or {}) if done is not None else {}
    ready = done is not None and done.exit_code == 0 and not outcome.get("already_exists")
    with c2:
        if pane.governed_or(root) and st.button("Add this label file", type="primary", disabled=not ready,
                                                key=_b("file.add", root)):
            _write(root, argv, name)
    if done is None:
        st.caption("Check first: what the file holds is shown before it is added.")
    elif done.exit_code == 0:
        what = "a number per recording session" if outcome.get("kind") == "value" else \
            model_view.MODE_WORDS.get(outcome.get("mode") or "", outcome.get("mode"))
        st.caption(f"{str(what).capitalize()}, {model_view.supplied_words(outcome.get('supplied') or path)}.")
        _render_counts(outcome)
        if outcome.get("already_exists"):
            st.caption(f"A label file named `{name}` exists. Choose another name, or tick *Replace*.")
    else:
        pane.refusal(done)
    pane.last_outcome(root, RUNNER, "the label file is added; it is listed above.")


def render_make(root: str, filesystem, files: tuple[model_view.LabelFile, ...], *,
                analysis: str | None = None) -> None:
    """Make a label file from a participants column, top-down: the column, the kind of label it allows, what each
    label describes, the name and the description; then the command, checked by the runner's dry run, then written."""
    columns = cache.label_columns(root, filesystem)
    if columns.problem:
        st.warning("RISE UP can't read the participants file, which a label file is made from:\n\n"
                   f"{columns.problem}", icon="⚠️")
        st.caption("Add a participants file (participants.tsv, .csv or .parquet) to the dataset folder, or fix the "
                   "one there; the **Dataset** tab says what it found.")
        return
    if not columns.kinds:
        st.info("The participants file has no column a label could come from: a code, a word or a number.")
        return
    usable = [m for m, why in columns.modes.items() if why is None]
    if not usable:
        st.info("A label file needs to say what each label describes, and this dataset can't place one yet:\n\n"
                + "\n".join(f"- {model_view.DESCRIBES_WORDS[m]}: {why}" for m, why in columns.modes.items()))
        return

    # 1. The column first, each with its kind; those of the kind the analysis reads first.
    column = st.selectbox("Which column of the participants file holds the labels?",
                          model_view.label_column_order(columns, analysis=analysis), index=None,
                          key=_k("column", root), placeholder="Choose a column",
                          format_func=lambda c: model_view.label_column_option(columns, c))
    if column is None:
        st.caption(model_view.new_label_file_needs(["a column"]))
        return

    # 2. The kind of label: only what that column allows.
    offered, preselected = model_view.label_kinds(columns, column, analysis=analysis)
    bands_text = None
    if not offered:
        kind = "categories"
        st.markdown("Each value is a category.")
        if column in columns.levels:
            st.caption("Its codes mean: " + "; ".join(f"{k} = {v}" for k, v in columns.levels[column].items()))
    else:
        pane.term("number")
        kind = _follow(_k("kind", root), f"{_KEY}::kind_auto.{root}", preselected)
        if len(offered) == 1:
            st.markdown(f"{model_view.LABEL_KIND_WORDS[offered[0]]}.",
                        help="Keeping the numbers is offered where each label can describe one recording session: "
                             + (columns.modes.get("session") or "") + ".")
            kind = offered[0]
        else:
            kind = st.radio("The kind of label", list(offered), key=_k("kind", root),
                            format_func=model_view.LABEL_KIND_WORDS.get, horizontal=True,
                            label_visibility="collapsed")
        if kind == "ranges":
            text = st.text_input(
                "Ranges", key=_k("bands", root), placeholder="name=low:high, ... (for example: low=:10,high=20:)",
                help="Each range is name=low:high, and each range becomes a category. The low end is included and "
                     "the high end is not; leave an end empty to leave it open. A value in no range gives no label. "
                     "The thresholds are yours to choose: RISE UP suggests none.").strip()
            if text:
                try:
                    bands = labels_io.parse_bands(text)
                except ValueError as error:
                    st.error(str(error))
                else:
                    bands_text = labels_io.format_bands(bands)
                    st.markdown("\n".join(f"- **{b.name}**: {b.describe(column)}" for b in bands))

    # 3. What each label describes.
    modes, why = model_view.label_modes(columns, kind)
    if len(modes) == 1:
        mode = modes[0]
        st.markdown(model_view.DESCRIBES_ONE_WORDS[mode], help=why)
    else:
        mode = st.radio("What each label describes", list(modes), key=_k("mode", root), horizontal=True,
                        format_func=model_view.DESCRIBES_WORDS.get,
                        help="A recording session's label holds for that session; a period's, for every day from "
                             "its start date to its end date.")

    # 4. The name, pre-filled with the column's; 5. the description, from participants.json.
    name_key, description_key = _k("name", root), _k("description", root)
    _prefill(name_key, f"{_KEY}::name_auto.{root}", model_view.name_from(column))
    _prefill(description_key, f"{_KEY}::description_auto.{root}", columns.descriptions.get(column, ""))
    name = st.text_input("Name", key=name_key,
                         help="This is how the label file is called on every tab, saved as labels/<name>.parquet: "
                              "letters, digits, '.', '_' or '-'.").strip()
    description = st.text_input("Description (optional)", key=description_key,
                                help="Shown next to the label file's name wherever it is listed.").strip()
    exists = name in {f.name for f in files}
    replace = st.checkbox("Replace the label file of this name", key=_k("replace", root)) if exists else False
    if name and _is_written(root, name, exists=exists, replace=replace):
        return
    if exists and not replace:
        st.caption(f"A label file named `{name}` exists. Choose another name, or tick *Replace*.")

    missing = [what for what, value in (("a name", name),) if not value]
    if kind == "ranges" and not bands_text:
        missing.append("the ranges")
    if missing:
        st.caption(model_view.new_label_file_needs(missing))
        return
    argv = model_view.labels_argv(root, labelling=name, column=column, mode=mode, bands=bands_text,
                                  kind="value" if kind == "values" else None, description=description or None,
                                  overwrite=replace)
    problem = pane.show_command(RUNNER, argv, caption="This is exactly what RISE UP will run. You can copy it, run "
                                                      "it in a terminal, or quote it in your methods.")
    if problem:
        return
    check_key = _check_keys(root)[0]
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Check", key=_b("check", root), help="Reads the participants file and counts the label "
                     "rows each category would get. Writes nothing."):
            pane.check(RUNNER, argv, check_key)
    done = pane.checked(argv, check_key)
    ready = done is not None and done.exit_code == 0 and (not exists or replace)
    with c2:
        if pane.governed_or(root) and st.button("Write the label file", type="primary", disabled=not ready,
                                                key=_b("write", root)):
            _write(root, argv, name)
    if done is None:
        st.caption("Check first: the counts per category are shown before anything is written.")
    elif done.exit_code == 0:
        _render_counts(done.outcome or {})
    else:
        pane.refusal(done)
    pane.last_outcome(root, RUNNER, "the label file is written; it is listed above.")


def _prefill(key: str, last_key: str, new: str) -> None:
    """Pre-fill a text field from its source before it is drawn: ``model_view.prefilled`` says whether the source's
    value replaces what the field holds (it never replaces what the reader typed)."""
    value = model_view.prefilled(st.session_state.get(key), st.session_state.get(last_key), new)
    st.session_state[last_key] = new
    if value != st.session_state.get(key):
        st.session_state[key] = value


def _follow(key: str, last_key: str, new: str | None) -> str | None:
    """A preselected choice that follows its source (the analysis chosen in ①) until the reader changes it: set
    before the widget is drawn, as :func:`_prefill` sets a text."""
    if new is not None:
        _prefill(key, last_key, new)
    return st.session_state.get(key)


def _render_counts(outcome: dict) -> None:
    counts = outcome.get("state_counts") or []
    st.markdown(f"**What it would write:** {outcome.get('n_rows', 0):,} label rows for "
                f"{outcome.get('n_participants', 0):,} people.")
    if counts:
        st.dataframe([{"category": c["state"], "means": c.get("description") or "", "rows": c["n_rows"],
                       "people": c["n_participants"]} for c in counts], hide_index=True, width="stretch")
    if outcome.get("values"):
        st.markdown(f"**Numbers** {outcome['values']}.")
    for name, n in (outcome.get("left_out") or {}).items():
        st.caption(f"{plural(n['n_rows'], 'row')} of {plural(n['n_participants'], 'person', 'people')} "
                   f"{model_view.left_out_words(name)}.")


__all__ = ["render_file", "render_files", "render_make", "render_new", "take_written"]
