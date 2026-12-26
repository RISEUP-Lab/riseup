"""Preprocess ▸ Features: compute window-level features from the canonical tables.

**It renders; it decides nothing.** Which signals can be swept, which choices
each signal permits, what a feature set already holds and what a sweep costs
are :mod:`riseup.viz.views.preprocess`; launching, progress and Stop are the
Canonical tables pane's own machinery, reused.

**The scientific choices are the content.** Five settings of
``riseup.run.windowing`` have no default and each changes what a value means,
so every one starts empty, says in plain words what it decides, and the
button stays disabled until all are chosen. The two pairings the runner
refuses are enforced in the controls, so an invalid combination cannot be
picked; and nothing is pre-filled from what the cohort seems to be.

**The choices outlast a visit elsewhere**: each control of the form is a choice
(:func:`_k`), kept by the Preprocess tab's one :func:`riseup.dashboard.pane.keep`
with the Canonical tables form's.
"""

from __future__ import annotations

import typing as t

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import pane
from riseup.dashboard import state
from riseup.dashboard.tabs import preprocess as tables_pane
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.windowing import classical
from riseup.viz import docs
from riseup.viz.views import features as features_view
from riseup.viz.views import preprocess as pp
from riseup.viz.views import split_use
from riseup.viz.words import plural
from riseup.viz.words import size_words

_KEY = "riseup.preprocess.feat"
RUNNER = pp.FEATURES_RUNNER

#: What each undefaulted choice decides, in the reader's words. The words are
#: the feature set's own (``features_view.CONFIG_WORDS``), so what a set later
#: says it was computed with is what the user was asked here.
_WORDS = {
    key: features_view.CONFIG_WORDS[key]
    for key in ("max_gap_days", "descriptive_gate", "hourly_wear_rule", "max_signal_value",
                "cosinor_transform")
}

#: The window settings' words, by this form's names for them: the one map
#: (``features_view.CONFIG_WORDS``), which Study design ③ reads too, so the
#: two tabs call one setting by one name.
_WINDOW_WORDS = {
    dest: features_view.CONFIG_WORDS[key]
    for dest, key in (("epoch_length_s", "epoch_length_s"), ("window_length", "length"),
                      ("window_step_size", "step_size"), ("max_gap_days", "max_gap_days"))
}


def _k(name: str, root: str, signal: str | None = None) -> str:
    """The key of the form's control ``name`` on ``root``: one of :data:`_FORM_FIELDS` is named a choice, which the
    Preprocess tab keeps while the form is not drawn (``pane.keep``)."""
    key = f"{_KEY}.{name}.{root}" + (f".{signal}" if signal else "")
    return pane.choice(tables_pane.PREFIX, key) if name in _FORM_FIELDS else key


def _initial(key: str, **default: t.Any) -> dict:
    """A widget's default, unless its value was already set (e.g. from a feature set's settings).

    Streamlit warns when a widget is given both, so the default is passed only
    while the session holds nothing for that key.
    """
    return {} if key in st.session_state else default


#: The controls that make up the form, by name (a signal-dependent one is keyed by signal too): the reader's choices.
_FORM_FIELDS: tuple[str, ...] = (
    "epoch_length_s", "signal_column", "window_length", "window_step_size", "max_gap_days",
    "descriptive_gate", "hourly_wear_rule", "no_ceiling", "max_signal_value", "cosinor_transform",
    "min_valid_days_per_window", "min_wear_fraction_per_hour", "min_valid_hours_per_day",
    "min_populated_profile_bins", "timezone", "no_respect_sessions", "split", "split_set",
)


def render() -> None:
    """Draw the Features sub-tab."""
    root = str(state.root())
    filesystem = state.filesystem()
    st.caption(
        "RISE UP cuts the canonical tables into windows of whole days and computes features "
        "for each: circadian rhythm features, which describe the signal's 24-hour pattern "
        "(cosinor, IS, IV, RA, L5, M10), and the signal's average and variability (mean, sd, "
        "cv). Each set of settings is saved as its own feature set, so several can live side "
        "by side."
    )
    methods = docs.markdown_link(pp.FEATURES_METHODS_PAGE, "Circadian and descriptive features")
    if methods:
        st.caption(f"What each feature measures, and how it is computed: {methods}.")
    summary = pp.store_summary(root, filesystem=filesystem)
    live, status, ours = tables_pane._is_live(root, filesystem)
    _render_sets(root, summary)
    if live:
        tables_pane._render_live(root, filesystem, status, ours)
        return
    tables_pane._render_last_run(root, only=(RUNNER,))
    lengths = sorted({t.epoch_length_s for t in summary.tables if t.table == "epochs"})
    if not lengths:
        _render_no_epochs(root, filesystem, summary, None)
        return
    _render_compose(root, filesystem, summary, lengths)
    tables_pane._render_previous_runs(root, only=(RUNNER,))


def _render_no_epochs(root: str, filesystem, summary: pp.StoreSummary, epoch_length_s: int | None) -> bool:
    """Why no feature can be computed at this resolution, said in place of the form; ``False`` where one can."""
    waits = pp.feature_build_words(root, summary, epoch_length_s, filesystem=filesystem)
    if waits:
        st.warning(waits, icon="⚠️")
    elif not summary.epochs_finished(epoch_length_s):
        st.info("Build the canonical tables first, on the **Canonical tables** tab. Features "
                "are computed from them.", icon="ℹ️")
    else:
        return False
    return True


# --- what exists ------------------------------------------------------------------------


def _describe(slug: str, config: dict) -> str:
    return features_view.set_label(config, slug)


#: The expander listing every feature set's recorded settings (:func:`_render_sets`).
SETTINGS_OF_SETS: str = "Settings of each feature set"

#: Where a sweep's settings are shown once it has run, as the command's caption says it.
RECORDED_WITH_SET: str = f"with the feature set, under **{SETTINGS_OF_SETS}** above once it is computed"


def _render_sets(root: str, summary: pp.StoreSummary) -> None:
    st.subheader("Feature sets in this dataset")
    if not summary.feature_sets:
        st.markdown("None yet.")
        return
    for f in summary.feature_sets:
        state_word = "✅ complete" if f.complete else "⚠️ unfinished"
        build = " · ⚠️ from an earlier build of the tables" if f.from_earlier_build else ""
        st.markdown(f"`{f.slug}`: {_describe(f.slug, f.config)} · {state_word}{build}")
    with st.expander(SETTINGS_OF_SETS):
        keys = [k for k in features_io.CONFIG_KEYS]
        rows = [{"setting": k, **{f.slug: _shown(f.config.get(k)) for f in summary.feature_sets}}
                for k in keys + ["timezone"]]
        rows.append({"setting": pp.SET_BUILD_ROW,
                     **{f.slug: pp.set_build_words(f.config) for f in summary.feature_sets}})
        st.dataframe(rows, hide_index=True, width="stretch")
        left, right = st.columns([3, 1])
        with left:
            chosen = st.selectbox("Start from the settings of", [f.slug for f in summary.feature_sets],
                                  key=_k("copy_from", root))
        with right:
            st.write("")
            if st.button("Use these settings", key=_k("copy", root)):
                config = next(f.config for f in summary.feature_sets if f.slug == chosen)
                _apply_config(root, config)
                st.rerun()


def _shown(value: t.Any) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _apply_config(root: str, config: dict) -> None:
    """Load a feature set's recorded settings into the controls below."""
    values = pp.config_values(config)
    signal = values.get("signal_column")
    st.session_state[_k("epoch_length_s", root)] = values.get("epoch_length_s")
    st.session_state[_k("signal_column", root)] = signal
    for dest in ("window_length", "window_step_size", "max_gap_days", "descriptive_gate",
                 "min_valid_days_per_window", "min_wear_fraction_per_hour",
                 "min_valid_hours_per_day", "min_populated_profile_bins"):
        if dest in values:
            st.session_state[_k(dest, root)] = values[dest]
    for dest in ("hourly_wear_rule", "cosinor_transform"):
        if dest in values:
            st.session_state[_k(dest, root, signal)] = values[dest]
    ceiling = values.get("max_signal_value")
    st.session_state[_k("no_ceiling", root)] = ceiling == "none"
    st.session_state[_k("max_signal_value", root)] = None if ceiling == "none" else ceiling
    st.session_state[_k("timezone", root)] = values.get("timezone") or ""
    st.session_state[_k("no_respect_sessions", root)] = bool(values.get("no_respect_sessions"))


# --- composing a sweep ----------------------------------------------------------------------


def _render_compose(root: str, filesystem, summary: pp.StoreSummary, lengths: list[int]) -> None:
    parser = tables_pane._parser(RUNNER)
    settings = {s.dest: s for s in pp.settings_for(RUNNER, parser)}
    values: dict[str, t.Any] = {}

    st.subheader("① What to compute")
    c1, c2, c3, c4 = st.columns([1.2, 2, 1, 1])
    with c1:
        label, _ = _WINDOW_WORDS["epoch_length_s"]
        # The help explains the resolutions offered here, never only the definition's 1-minute example.
        epoch_length_s = st.selectbox(label, lengths, key=_k("epoch_length_s", root),
                                      format_func=tables_pane._duration_label,
                                      help=features_view.resolution_words(lengths))
    if _render_no_epochs(root, filesystem, summary, epoch_length_s):
        return
    signals = cache.sweepable_signals(root, epoch_length_s, filesystem)
    if not signals:
        st.info("No signal at this resolution carries values to compute features from.")
        return
    from riseup.viz.views import recording as recording_view

    with c2:
        signal = st.selectbox("Signal", signals, key=_k("signal_column", root),
                              format_func=lambda c: recording_view.CHANNEL_LABELS.get(c, c))
    with c3:
        label, words = _WINDOW_WORDS["window_length"]
        length = st.number_input(label, min_value=1, step=1, help=words,
                                 key=_k("window_length", root),
                                 **_initial(_k("window_length", root),
                                            value=int(settings["window_length"].default)))
    with c4:
        label, words = _WINDOW_WORDS["window_step_size"]
        step = st.number_input(label, min_value=1, max_value=int(length), step=1, help=words,
                               key=_k("window_step_size", root),
                               **_initial(_k("window_step_size", root),
                                          value=min(int(settings["window_step_size"].default),
                                                    int(length))))
    values.update(epoch_length_s=epoch_length_s, signal_column=signal,
                  window_length=int(length), window_step_size=int(step))
    # Filled once the settings below are known: the name follows a split, the fit the gap.
    saved_slot = st.container()
    fit_slot = st.container()

    st.subheader("② Decisions with no default")
    more = docs.markdown_link(pp.WINDOWING_PAGE, "The six settings with no default")
    st.caption("Each of these changes what the features mean, so RISE UP does not choose for "
               "you." + (f" More: {more}." if more else ""))
    values.update(_render_decisions(root, filesystem, signal, epoch_length_s, int(length), int(step)))

    st.subheader("③ Quality thresholds")
    thresholds = [settings[d] for d in pp.COMMON_SETTINGS[RUNNER]
                  if d in settings and d not in ("epoch_length_s", "window_length", "window_step_size")]
    cols = st.columns(4)
    for i, setting in enumerate(thresholds):
        with cols[i % 4]:
            values[setting.dest] = _threshold(root, setting)
    with st.expander("Advanced"):
        values.update(_render_advanced(root, filesystem, settings))

    slug = pp.feature_slug(epoch_length_s=epoch_length_s, length=int(length), step_size=int(step),
                           signal=signal, split=values.get("split"), split_set=values.get("split_set"))
    saved_slot.caption(f"Saved as `features/{slug}/`.")
    gap = values.get("max_gap_days")
    fit = cache.window_fit(root, epoch_length_s, int(length), int(step), int(gap or 0),
                           not values.get("no_respect_sessions"), filesystem)
    fit_words = pp.window_fit_words(fit, length=int(length), gap_chosen=gap is not None)
    nothing_fits = fit.measured and fit.n_windows == 0
    if fit_words:
        if nothing_fits:
            fit_slot.warning(fit_words, icon="⚠️")
        else:
            fit_slot.caption(fit_words)
    min_days = values.get("min_valid_days_per_window")
    if not nothing_fits and min_days and not classical.circadian_applies(int(length), int(min_days)):
        st.warning(f"With {int(length)}-day windows and a minimum of {int(min_days)} valid days, "
                   "every window will report the circadian features as **not applicable**. "
                   "The average and variability are still computed.", icon="⚠️")

    missing = [label for dest, (label, _) in _WORDS.items() if values.get(dest) in (None, "")]
    ordered = list(settings.values())
    target = pp.feature_target(root, slug, pp.wanted_config(values, ordered), filesystem=filesystem)
    action = pp.feature_action(target, live=False)
    argv = pp.compose_argv(RUNNER, root, ordered, values, overwrite=action.overwrite)
    cost = cache.sweep_cost(root, epoch_length_s, filesystem)

    st.subheader("④ Command")
    refused = tables_pane._render_command(RUNNER, argv, missing, recorded=RECORDED_WITH_SET)

    st.subheader("⑤ Cost")
    if cost.n_bytes is not None:
        st.markdown(f"Reads **{size_words(cost.n_bytes, about=True)}** of your tables, "
                    f"for {plural(cost.n_participants, 'participant')}.")
    if cost.refusal:
        st.warning("This is more than RISE UP reads from the page. On a platform that monitors "
                   "data transfer, reading this much through the machine is what its monitoring "
                   "counts. **Run it deliberately from a terminal**, as an overnight run:",
                   icon="⚠️")
        st.code(pp.command_text(RUNNER, [*argv, "--force-full-read"]), language="bash",
                wrap_lines=True)
        return

    st.subheader("⑥ Run")
    _render_target(target)
    caveat = pp.feature_caveat_words(target, action)
    if caveat:
        st.caption(caveat)
    if missing:
        st.button(action.button, disabled=True, key=_k("go", root))
        st.caption("Choose the settings under **② Decisions with no default** first.")
        return
    if refused:
        st.button(action.button, disabled=True, key=_k("go", root))
        st.caption(tables_pane.REFUSED_NEXT_STEP)
        return
    if nothing_fits:
        st.button(action.button, disabled=True, key=_k("go", root))
        st.caption("No window fits your recordings with these settings, so there is nothing to "
                   "compute: see **① What to compute**.")
        return
    if action.kind == pp.ACTION_RECOMPUTE:
        sure = st.checkbox("Replace this feature set", key=_k("replace", root))
        if st.button("Recompute…", disabled=not sure, key=_k("go", root)):
            _confirm_recompute(root, argv, target)
        return
    if st.button(action.button, type="primary", key=_k("go", root)):
        done = pp.feature_progress(root, slug, filesystem=filesystem)
        tables_pane._launch(root, RUNNER, argv, done_at_start=0 if done is None else done.n_done)
    st.caption("To compute another signal with the same choices, pick it under ① once this "
               "run has finished; the choices that depend on the signal are asked again.")


def _render_decisions(root: str, filesystem, signal: str, epoch_length_s: int, length: int,
                      step: int) -> dict:
    out: dict[str, t.Any] = {}

    label, words = _WINDOW_WORDS["max_gap_days"]
    more = docs.docs_link(pp.GAP_METHODS_PAGE)
    out["max_gap_days"] = st.number_input(label, min_value=0, step=1,
                                          key=_k("max_gap_days", root),
                                          placeholder="needs your decision",
                                          help=f"{words}" + (f"\n\nMore: {more}" if more else ""),
                                          **_initial(_k("max_gap_days", root), value=None))
    with st.expander("What does this choice do to my data?"):
        st.caption("RISE UP measures, on a sample of participants, how many windows each gap "
                   "would give. Nothing is saved.")
        if st.button("Measure", key=_k("measure_gaps", root)):
            # Advanced is drawn below; the sessions choice is the one from the last run.
            respect = not st.session_state.get(_k("no_respect_sessions", root), False)
            st.session_state[_k("measured", root)] = (epoch_length_s, length, step, respect)
        measured = st.session_state.get(_k("measured", root))
        if measured:
            preview = cache.gap_preview(root, *measured, filesystem)
            _render_gap_preview(preview, measured)

    def words_for(dest: str) -> t.Callable[[str], str]:
        return lambda value: pp.choice_words(dest, value)

    label, words = _WORDS["descriptive_gate"]
    out["descriptive_gate"] = st.radio(label, ["worn", "observed"], horizontal=True,
                                       key=_k("descriptive_gate", root), help=words,
                                       format_func=words_for("descriptive_gate"),
                                       **_initial(_k("descriptive_gate", root), index=None))

    label, words = _WORDS["hourly_wear_rule"]
    rules = pp.hourly_wear_rules_for(signal)
    out["hourly_wear_rule"] = st.radio(
        label, list(rules), horizontal=True, key=_k("hourly_wear_rule", root, signal), help=words,
        format_func=words_for("hourly_wear_rule"),
        **_initial(_k("hourly_wear_rule", root, signal), index=0 if len(rules) == 1 else None),
    )
    if len(rules) == 1:
        st.caption(f"Only **{pp.choice_words('hourly_wear_rule', rules[0])}** is offered: counting "
                   "an hour with any reading above zero as worn makes sense only for step counts.")

    _, words = _WORDS["max_signal_value"]
    c1, c2 = st.columns([2, 1])
    with c2:
        st.write("")
        no_ceiling = st.checkbox("No ceiling", key=_k("no_ceiling", root))
    with c1:
        ceiling = st.number_input(pp.ceiling_label(signal, epoch_length_s), min_value=0.0,
                                  format="%g", key=_k("max_signal_value", root),
                                  disabled=no_ceiling, placeholder="needs your decision",
                                  help=words, **_initial(_k("max_signal_value", root), value=None))
    out["max_signal_value"] = "none" if no_ceiling else ceiling

    label, words = _WORDS["cosinor_transform"]
    transforms = pp.cosinor_transforms_for(signal)
    out["cosinor_transform"] = st.radio(
        label, list(transforms), horizontal=True, key=_k("cosinor_transform", root, signal),
        help=words, format_func=words_for("cosinor_transform"),
        **_initial(_k("cosinor_transform", root, signal),
                   index=0 if len(transforms) == 1 else None),
    )
    return out


def _render_advanced(root: str, filesystem, settings: dict[str, pp.Setting]) -> dict:
    """Whether a window may cross sessions, who is computed, and how the run is batched.

    The two settings that only bound a very large run's reads stay in the
    terminal, named with what they do.
    """
    out: dict[str, t.Any] = {}
    sessions = settings["no_respect_sessions"]
    if pp.sessions_bound_windows(root, filesystem=filesystem):
        st.checkbox(sessions.label, value=False, disabled=True, key=_k("sessions_locked", root),
                    help=tables_pane._help(sessions))
        st.caption("This dataset's description says its devices were issued and returned, so a "
                   "window always stays inside one session.")
        out["no_respect_sessions"] = False
    else:
        key = _k("no_respect_sessions", root)
        out["no_respect_sessions"] = st.checkbox(sessions.label, key=key, help=tables_pane._help(sessions),
                                                 **_initial(key, value=False))

    splits = pp.split_choices(cache.split_summaries(root, filesystem))
    if splits:
        split_setting, set_setting = settings["split"], settings["split_set"]
        left, right = st.columns(2)
        with left:
            split = st.selectbox(split_setting.label, [None, *splits], key=_k("split", root),
                                 format_func=lambda s: "No: everyone" if s is None else s,
                                 help=tables_pane._help(split_setting))
        with right:
            part = st.selectbox(set_setting.label, list(splits[split]) if split else [],
                                key=_k("split_set", root, split), disabled=split is None,
                                format_func=split_use.set_words,
                                placeholder="Choose a split first", help=tables_pane._help(set_setting))
        out["split"], out["split_set"] = (split, part) if split else (None, None)

    batch = settings["batch_size"]
    if out.get("split"):
        st.caption(f"{batch.label}: not used with a split, whose run reads the tables one part "
                   "at a time.")
        out["batch_size"] = None
    else:
        out["batch_size"] = tables_pane._widget(root, RUNNER, batch, out)

    terminal = [settings[d] for d in _TERMINAL_EXAMPLES if d in settings]
    if terminal:
        # In words here; the flags only in the command fragment below them (a label or a sentence names none).
        st.markdown("**Only from a terminal**, for very large datasets: copy the command below into a "
                    "terminal and add the setting at its end, written as shown under this list.\n"
                    + "\n".join(f"- **{s.label}**: {s.plain}" for s in terminal))
        st.code("\n".join(f"{s.flag} {_TERMINAL_EXAMPLES[s.dest]}" for s in terminal), language="bash")
        st.caption("For example: the first 80 parts of the dataset, or a read budget of 6 GiB.")
    return out


#: The settings left to a terminal, each with an example value as it is written after its flag.
_TERMINAL_EXAMPLES: dict[str, str] = {"shards": "0-79", "byte_budget_gib": "6"}


def _render_gap_preview(preview: pp.GapPreview, measured: tuple) -> None:
    if preview.refusal:
        st.warning(preview.refusal)
        return
    length, step = measured[1], measured[2]
    st.caption(f"{preview.n_sampled} of {preview.n_participants} participants read"
               + (f" ({size_words(preview.n_bytes, about=True)})" if preview.n_bytes else "")
               + f", {length}-day windows every {step} day(s).")
    st.dataframe(
        preview.rows.rename(columns={"max_gap_days": "gap bridged (days)",
                                     "blocks": "unbroken stretches", "windows": "windows"}),
        hide_index=True,
    )
    if len(preview.gaps):
        common = ", ".join(f"{int(n)} day(s): {int(c)}×" for n, c in preview.gaps.head(5).items())
        st.caption(f"Most common gaps in the sample: {common}. Longest: "
                   f"{int(preview.gaps.index.max())} days.")
    else:
        st.caption("No gaps at all in the sample: every participant's record is continuous.")


def _threshold(root: str, setting: pp.Setting) -> t.Any:
    """A quality threshold, in the feature set's own words, so a set later says what was asked here."""
    key = _k(setting.dest, root)
    label, help_text = features_view.CONFIG_WORDS.get(setting.dest, (setting.label, setting.plain))
    if setting.dest == "timezone":
        text = st.text_input(label, key=key, placeholder="e.g. Europe/London", help=help_text)
        return text.strip() or None
    if setting.kind is float:
        return st.number_input(label, key=key, format="%g", help=help_text,
                               **_initial(key, value=float(setting.default)))
    # A whole-number threshold keeps the range the view gives it (pp.SETTING_BOUNDS): the hours worn for a valid
    # day start at 1, since the runner refuses 0 or below.
    low, high = setting.bounds or (None, None)
    return st.number_input(label, step=1, key=key, help=help_text, min_value=low, max_value=high,
                           **_initial(key, value=int(setting.default)))


def _render_target(target: pp.FeatureTarget) -> None:
    if not target.exists:
        return
    if target.differs:
        lines = "\n".join(f"- **{k}**: saved {_shown(a)}, now {_shown(b)}" for k, a, b in target.differs)
        st.warning("A feature set with this name already exists, **with different settings**. "
                   "RISE UP never mixes the two, so computing these settings replaces it:\n\n"
                   + lines, icon="⚠️")
    elif target.only_recomputed:
        st.warning("This feature set was computed from an earlier build of the tables. It can "
                   "only be recomputed, not continued.", icon="⚠️")
    elif target.complete:
        st.info("This feature set already exists with these settings.", icon="ℹ️")
    else:
        st.info("This feature set was started with these settings and not finished; resuming "
                "continues from where it stopped.", icon="ℹ️")


@st.dialog("Recompute this feature set?")
def _confirm_recompute(root: str, argv: list[str], target: pp.FeatureTarget) -> None:
    st.markdown(f"`features/{target.slug}/` will be **deleted and computed again** with the "
                "settings shown.")
    if target.differs:
        st.markdown("It was computed with different settings:")
        st.markdown("\n".join(f"- **{k}**: {_shown(a)} → {_shown(b)}" for k, a, b in target.differs))
    st.markdown("Other feature sets are not touched.")
    left, right = st.columns(2)
    if left.button("Recompute", type="primary", key=f"{_KEY}.confirm"):
        tables_pane._launch(root, RUNNER, argv, done_at_start=0)
    if right.button("Cancel", key=f"{_KEY}.cancel"):
        st.rerun()


__all__ = ["render"]
