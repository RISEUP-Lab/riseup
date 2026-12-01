"""Study design ▸ a new split: the dataset's splits, and a new one drawn here or saved from the user's file.

**It renders; it decides nothing.** A split's people are dealt into *folds* (the code's parts) and its three task
sets are the training, model-selection and evaluation sets. The splits and what
they hold, the columns one may be balanced on and the command are :mod:`riseup.viz.views.model`'s; the words, the
table of splits and what a check shows are :mod:`riseup.viz.views.split_use`'s; the draw, the balance and every
refusal are ``riseup.run.split``'s. Before a split is saved its ``--dry-run`` runs and the page shows the people per
fold and set, each balancing source's spread across them, and the runner's warnings, exactly. Every setting the page
does not ask keeps the runner's recorded default, which the runner prints and records. **On a governed root the page
shows the command and saves nothing**. The split belongs to Study
design, not to Models: it depends on the question, not on a model, and is saved before any model sees
the data.

A draw asks for folds, from which the three sets are made too (fold 0 the evaluation set, fold 1 the model-selection
set, the rest the training set), so one split serves both hold-out and nested cross-validation; under hold-out, it
may instead be drawn by shares, with no folds (``--fractions``).

A split the study made itself is saved from its file the same way: the command is
``riseup.run.split --from-file`` (:func:`riseup.viz.views.model.split_file_argv`), its ``--dry-run`` reports the
people per set and fold as the file gives them, and the people it leaves out or that the dataset does not hold, and
**Save this split** is offered for exactly the command checked, on a local root only. What the file holds is said in
a popover (``viz.views.model.OWN_SPLIT_FILE_WORDS``).
"""

from __future__ import annotations

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import pane
from riseup.preprocessing.io import paths
from riseup.viz import docs
from riseup.viz.views import split_use as words
from riseup.viz.views import model as model_view
from riseup.viz.words import example_path

PREFIX = "riseup.design"
_KEY = f"{PREFIX}.split"
RUNNER = model_view.SPLIT_RUNNER

#: The two ways to a new split.
_DRAW, _FILE = "draw", "file"
_WAYS = {_DRAW: "Draw one", _FILE: "Use your own file"}



def _k(name: str, root: str) -> str:
    return pane.choice(PREFIX, f"{_KEY}.{name}.{root}")


def _b(name: str, root: str) -> str:
    return f"{_KEY}.do.{name}.{root}"


def render_splits(summaries) -> None:
    """The dataset's splits: people per fold and set, and how each was made."""
    if not summaries:
        st.markdown(words.NO_SPLITS_WORDS)
        return
    st.dataframe(words.splits_table(summaries), hide_index=True, width="stretch")


def render_new(root: str, filesystem, summaries, *, protocol: str | None = None) -> None:
    """A new split: drawn here, or saved from the user's own file. ``protocol`` is the one the design chosen in ⑤
    names, if any: a draw by shares is offered under hold-out."""
    st.markdown(f"**{words.NEW_HEADING}**")
    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        way = st.radio(words.NEW_HEADING, list(_WAYS), key=_k("way", root), horizontal=True, format_func=_WAYS.get,
                       label_visibility="collapsed")
    with right:
        with st.popover("What your own file holds", icon=":material/upload_file:"):
            st.markdown(model_view.OWN_SPLIT_FILE_WORDS)
            more = docs.markdown_link(model_view.OWN_SPLIT_PAGE, words.OWN_FILE_LINK)
            if more:
                st.markdown(more + ".")
    if way == _FILE:
        render_file(root, filesystem, summaries)
    else:
        render_draw(root, filesystem, summaries, shares=protocol == words.SINGLE_SPLIT)


def render_file(root: str, filesystem, summaries) -> None:
    """Save the user's own split file: composed, checked by the runner's dry run (what it would save), then saved."""
    st.caption(words.FILE_CAPTION)
    c1, c2 = st.columns(2)
    with c1:
        path = paths.typed_path(st.text_input(
            "Your file", key=_k("file.path", root), placeholder=f"for example: {example_path('data', 'my_split.csv')}",
            help="The full path to a csv, tsv or parquet file on this computer, one row per person."))
    with c2:
        name = st.text_input(words.NAME_LABEL, key=_k("file.name", root), placeholder="for example: mine_v1",
                             help=words.NAME_HELP).strip()
    outside = st.checkbox("Leave out the people your file does not list", key=_k("file.outside", root),
                          help="They are put in no set: no model is fitted, chosen or scored on them. Left unticked, "
                               "a file that misses anyone this dataset holds is refused.")
    exists = name in {s.name for s in summaries}
    replace = (st.checkbox(words.REPLACE_LABEL, key=_k("file.replace", root), help=words.REPLACE_HELP)
               if exists else False)
    missing = [what for what, value in (("your file", path), ("a name", name)) if not value]
    if missing:
        st.caption(words.still_needs_words(missing))
        return
    argv = model_view.split_file_argv(root, name=name, path=path, outside_split=outside, overwrite=replace)
    if pane.show_command(RUNNER, argv):
        return
    check_key = f"{_KEY}.file_checked.{root}"
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Check the file", key=_b("file.check", root), help="Reads the file and checks it as saving "
                     "would, and shows what it would save. Writes nothing."):
            pane.check(RUNNER, argv, check_key)
    done = pane.checked(argv, check_key)
    with c2:
        if pane.governed_or(root) and st.button(words.SAVE_LABEL, type="primary",
                                                disabled=done is None or done.exit_code != 0,
                                                key=_b("file.freeze", root)):
            pane.run_short(root, RUNNER, argv)
            st.rerun()
    if done is None:
        st.caption(words.CHECK_FIRST_FILE_WORDS)
    elif done.exit_code == 0:
        _render_balance(done.outcome or {})
    else:
        pane.refusal(done)
    pane.last_outcome(root, RUNNER, words.SAVED_WORDS)


def render_draw(root: str, filesystem, summaries, *, shares: bool = False) -> None:
    """Draw a split: composed, checked by the runner's dry run (the balance shown), then saved. ``shares`` offers a
    draw by shares with no folds (under hold-out)."""
    labelled = [f.name for f in cache.label_files(root, filesystem) if f.problem is None and f.kind == "state"]
    columns = cache.stratify_columns(root, filesystem)
    name = st.text_input(words.NAME_LABEL, key=_k("name", root), placeholder="for example: mine_v1",
                         help=words.NAME_HELP).strip()
    by_shares = bool(shares and st.checkbox(words.SHARES_LABEL, key=_k("by_shares", root)))
    n_folds = fractions = None
    if by_shares:
        f1, f2, f3 = st.columns(3)
        given = {}
        for column, (short, placeholder) in zip((f1, f2, f3), (("fit", "e.g. 0.5"), ("select", "e.g. 0.25"),
                                                               ("evaluate", "e.g. 0.25"))):
            with column:
                given[short] = st.number_input(words.SHARE_LABELS[short], min_value=0.0, max_value=1.0, value=None,
                                               format="%g", key=_k(short, root), placeholder=placeholder)
        if None not in given.values():
            fractions = given
    else:
        n_folds = st.number_input(words.FOLDS_LABEL, min_value=words.MIN_FOLDS, step=1, value=None,
                                  key=_k("n_folds", root), placeholder="needs your decision")
        st.caption(words.FOLDS_CAPTION)
    st.markdown(f"**{words.BALANCE_LABEL}**")
    st.caption(words.BALANCE_CAPTION)
    b1, b2 = st.columns(2)
    with b1:
        labelling = st.selectbox("On a label file", labelled, index=None, key=_k("labelling", root),
                                 placeholder="No label file")
    with b2:
        picked = st.multiselect("On participants columns", list(columns), key=_k("columns", root),
                                placeholder="No column")
    stratify: list[str] = []
    for column in picked:
        if columns[column] == "numeric":
            bins = st.text_input(f"Bins for {column}", key=_k(f"bins.{column}", root),
                                 placeholder="q3 (three bins of equal size), or cut points such as 1960,1975",
                                 help="A number is balanced in bins: qN for N bins of equal size, or the cut "
                                      "points.")
            stratify.append(f"{column}:{bins.strip()}" if bins.strip() else column)
        else:
            stratify.append(column)
    exists = name in {s.name for s in summaries}
    replace = st.checkbox(words.REPLACE_LABEL, key=_k("replace", root), help=words.REPLACE_HELP) if exists else False
    missing = [what for what, value in (("a name", name),) if not value]
    if by_shares and fractions is None:
        missing.append("the three shares")
    elif not by_shares and n_folds is None:
        missing.append("the number of folds")
    if missing:
        st.caption(words.still_needs_words(missing))
        return
    argv = model_view.split_argv(root, name=name, n_folds=None if n_folds is None else int(n_folds),
                                 fractions=fractions, stratify_labelling=labelling, stratify_columns=stratify,
                                 overwrite=replace)
    problem = pane.show_command(RUNNER, argv, caption=words.DEFAULTS_CAPTION)
    if problem:
        return
    check_key = f"{_KEY}.checked.{root}"
    c1, c2 = st.columns(2)
    with c1:
        if st.button(words.CHECK_LABEL, key=_b("check", root), help=words.CHECK_HELP):
            pane.check(RUNNER, argv, check_key)
    done = pane.checked(argv, check_key)
    with c2:
        if pane.governed_or(root) and st.button(words.SAVE_LABEL, type="primary",
                                                disabled=done is None or done.exit_code != 0,
                                                key=_b("freeze", root)):
            pane.run_short(root, RUNNER, argv)
            st.rerun()
    if done is None:
        st.caption(words.CHECK_FIRST_DRAW_WORDS)
    elif done.exit_code == 0:
        _render_balance(done.outcome or {})
    else:
        pane.refusal(done)
    pane.last_outcome(root, RUNNER, words.SAVED_WORDS)


def _render_balance(outcome: dict) -> None:
    """What a draw or a supplied file would save, from the runner's outcome record (its exact counts), in
    ``split_use.balance_of``'s words."""
    balance = words.balance_of(outcome)
    st.markdown(balance.save)
    for note in balance.notes:
        st.caption(note)
    for line in (balance.folds, balance.sets):
        if line:
            st.markdown(line)
    for line, table in balance.tables:
        st.markdown(line)
        st.dataframe(table, width="stretch")
    for warning in balance.warnings:
        st.warning(warning, icon="⚠️")


__all__ = ["render_draw", "render_file", "render_new", "render_splits"]
