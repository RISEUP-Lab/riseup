"""Models ▸ a model's hyperparameters: a form by default, or the same as YAML, both through one gate.

**It renders; it decides nothing**; the form is the default view.
Under its heading (``models_view.settings_heading``) it says what a hyperparameter is and how a
search chooses them under the design (``models_view.settings_explanation``). One row per parameter of the model's
declared domain (``experiments.design.settings``) but a setting of the computer (``models_view.asked_settings``:
``n_jobs``, left at its default), with its default and its domain in words, given as its default, one value, values
to try or a range. Above them, **how its hyperparameters are set**: one value
each, preselected so a search is never forced; searched, then the search method and how many combinations; or written
in YAML. Where that is not asked (under Describe, ``models_view.search_offered``, or for a model with no
hyperparameter a search may try, or none) a caption says so, and a toggle opens the YAML instead. A search's seed is
never asked: ``models_view.SEARCH_SEED``, shown read only in Models ⑤. A setting read under one choice only is shown
while that choice reads it (``viz.views.models_view.settings_shown``, on ``models.domains.reads``), so the form never
sends one its choice does not read. **The YAML** is the same hyperparameters as a search file, opened on the form's
state (``compose.search_template``), for a reader who prefers to write it (a search over a choosing parameter with
each choice's own settings is written there, in ``one_of`` alternatives); edits there are not copied back into the
form.

**One gate**: whichever view is open, its text goes through ``compose.read_search`` with the experiment as composed
so far (the task, the protocol, the model's inputs): the loader's own checks, and its refusal shown in its words. A
network also asks what its early stopping watches (``early_stopping_on``).
"""

from __future__ import annotations

import dataclasses
import json
import typing as t

import streamlit as st

from riseup.dashboard import pane
from riseup.experiments import compose
from riseup.experiments import design as design_reads
from riseup.viz.views import models_view

PREFIX = "riseup.models"
_KEY = f"{PREFIX}.set"


@dataclasses.dataclass(frozen=True)
class Settings:
    """A model's settings, read by the gate: what a rung is built from.

    ``params`` the fixed values (those at their default dropped), ``search`` the normalised search or ``None``,
    ``early_stopping_on`` a network's field or ``None``; ``refusal`` the gate's words, or ``None`` when it passed
    (then the settings may be added).
    """

    params: dict
    search: dict | None
    early_stopping_on: str | None
    refusal: str | None


def _k(name: str, model: str, root: str) -> str:
    return pane.choice(PREFIX, f"{_KEY}.{model}.{name}.{root}")


def _start(name: str, model: str, root: str, value: t.Any) -> str:
    """:func:`_k` for a widget starting at ``value``, set as its state (``pane.start``), never as its default too."""
    return pane.start(PREFIX, f"{_KEY}.{model}.{name}.{root}", value)


def _last(model: str, root: str) -> str:
    return f"{PREFIX}::settings.{model}.{root}"


def render(root: str, model: str, *, task: dict, protocol: str, inner: str | None, sources: t.Sequence[str],
           channels: t.Sequence[str], metric: str | None, check: bool = True,
           clustering: bool = False, night_sets: t.Mapping[str, t.Mapping[str, t.Any]] | None = None,
           ) -> Settings | None:
    """Draw the hyperparameters of ``model`` under their heading and read them through the gate; ``None`` while the
    form is incomplete.

    ``check`` false draws the form but runs no gate (``None``): the model has nothing to read yet
    (``models_view.inputs_missing``), or the panes above have not given what the check needs
    (``models_view.check_waits``: ①'s answer under nested cross-validation), which the form says is still to choose,
    so the loader's refusal of a model reading nothing, or of an experiment with an answer still to give, is never
    shown as a refusal of its hyperparameters. A setting of the computer, not of the model
    (``models_view.COMPUTE_ONLY_SETTINGS``: ``n_jobs``), is never asked, so it stays at its default. ``clustering``:
    a clustering model, whose explanation adds that it may be given a score of its own below. ``night_sets``: the
    night sets ``sources`` name (the form's own, not yet in the experiment), which the gate declares with the model.
    """
    rows = models_view.asked_settings([dataclasses.asdict(s) for s in design_reads.settings(model)])
    searchable = any(r["searchable"] for r in rows)
    asked = searchable and models_view.search_offered(protocol)
    st.markdown(models_view.settings_heading(protocol, searchable=searchable))
    st.caption(models_view.settings_explanation(protocol, inner, asked=asked, clustering=clustering))
    yaml_key = _k("yaml_text", model, root)
    how = None
    if asked:
        how_key = _k("search", model, root)
        how = st.radio(models_view.SEARCH_QUESTION, list(models_view.SEARCH_CHOICES), key=how_key,
                       format_func=models_view.SEARCH_CHOICES.get, horizontal=True, on_change=_seed_yaml_if_chosen,
                       args=(how_key, model, root, yaml_key))
        as_yaml = how == models_view.WRITE_YAML
    else:
        st.caption(models_view.no_search_words(protocol) if rows else models_view.NO_HYPERPARAMETERS)
        as_yaml = st.toggle(models_view.YAML_TOGGLE, key=_k("as_yaml", model, root), on_change=_seed_yaml,
                            args=(model, root, yaml_key), help=models_view.YAML_HELP)
    if as_yaml:
        st.caption(models_view.YAML_CAPTION)
        text = st.text_area(models_view.YAML_LABEL, key=yaml_key, height=320)
        missing: list[str] = []
    else:
        text, missing = _render_form(root, model, rows, search=how == "search")
    early_stopping_on = None
    if design_reads.is_network(model):
        early_stopping_on = st.radio("What early stopping watches", design_reads.early_stopping_choices(),
                                     key=_k("early_stopping_on", model, root), horizontal=True,
                                     format_func=models_view.EARLY_STOPPING_WORDS.get,
                                     help=models_view.EARLY_STOPPING_HELP)
    if missing:
        st.caption("Still to give: " + ", ".join(missing) + ".")
        return None
    if not check:
        return None
    search, params, refusal = compose.read_search(
        model, text, task=task, protocol=protocol, inner=inner, sources=sources, channels=channels, metric=metric,
        early_stopping_on=early_stopping_on, night_sets=night_sets)
    if refusal is not None:
        st.error(f"{models_view.REFUSED_LEAD}\n\n{refusal}", icon="❌")
    return Settings(params=params, search=search, early_stopping_on=early_stopping_on, refusal=refusal)


def _seed_yaml_if_chosen(how_key: str, model: str, root: str, yaml_key: str) -> None:
    """The question's callback: the YAML opens on the form as it stands when its answer is chosen."""
    if st.session_state.get(how_key) == models_view.WRITE_YAML:
        _seed_yaml(model, root, yaml_key)


def _seed_yaml(model: str, root: str, yaml_key: str) -> None:
    """The YAML opens on the form's hyperparameters as they stand (a callback, before the next page)."""
    last = st.session_state.get(_last(model, root)) or {}
    try:
        text = compose.search_template(model, params=last.get("params") or None, search=last.get("search"))
    except ValueError:
        text = compose.search_template(model)
    pane.put(PREFIX, yaml_key, text)


def _render_form(root: str, model: str, rows: list[dict], *, search: bool) -> tuple[str, list[str]]:
    """The form: the search method and how many combinations where a search was chosen (``search``), then one row per
    hyperparameter
    shown. Returns the hyperparameters as text, and what is missing."""
    if not rows:
        st.session_state[_last(model, root)] = {"params": {}}
        return json.dumps({"params": {}}), []
    method, n_trials, pending = models_view.NO_SEARCH, None, []
    if search:
        c1, c2 = st.columns([3, 1])
        with c1:
            picked = st.selectbox("Search method", list(models_view.METHOD_WORDS), index=None,
                                  key=_k("method", model, root), format_func=models_view.METHOD_WORDS.get,
                                  placeholder="needs your decision")
        if picked is None:
            pending.append("the search method")
        else:
            method = picked
        if method in ("random", "bayes"):
            with c2:
                n_trials = st.number_input("Combinations to try", min_value=1, step=1, value=None,
                                           key=_k("trials", model, root), placeholder="needs your decision",
                                           help=models_view.TRIALS_HELP)
    # Which settings are shown depends on the choices as the reader last left them (a choosing setting is never
    # itself conditional), so they are read back before any row is drawn.
    shown = models_view.settings_shown(rows, {r["name"]: _row_entry(root, model, r, method, draw=False)
                                              for r in rows})
    entries = {r["name"]: _row_entry(root, model, r, method, draw=True) for r in rows if r["name"] in shown}
    loss = entries.get("loss") or {}
    if "focal" in [loss.get("value"), *(loss.get("values") or [])]:
        st.caption(models_view.FOCAL_WORDS)
    body, missing = models_view.settings_body(rows, entries, method=method, seed=models_view.SEARCH_SEED,
                                              n_trials=None if n_trials is None else int(n_trials))
    st.session_state[_last(model, root)] = body
    return json.dumps(body), pending + missing


def _row_entry(root: str, model: str, row: dict, method: str, *, draw: bool) -> dict:
    """One setting's row, drawn (``draw``), or only read back from what the reader last chose."""
    name = row["name"]
    hows = models_view.settings_hows(row, method)
    how_key = _k(f"how.{name}", model, root)
    if not draw:
        how = st.session_state.get(how_key, hows[0])
        how = how if how in hows else hows[0]
        return {"how": how, "value": st.session_state.get(_k(f"value.{name}", model, root), row["default"])
                if how == "fixed" else None}
    words = f"**{name}**: {row['domain']}" + ("" if row["required"] else f"; default {json.dumps(row['default'])}")
    c1, c2, c3 = st.columns([3, 2, 3])
    with c1:
        st.markdown(words, help=row.get("description"))
    with c2:
        how = st.selectbox(f"{name}: how", hows, key=how_key, format_func=models_view.HOW_WORDS.get,
                           label_visibility="collapsed")
    entry: dict[str, t.Any] = {"how": how}
    with c3:
        if how == "fixed":
            entry["value"] = _value_input(root, model, row)
        elif how == "values":
            entry["values"] = _values_input(root, model, row)
        elif how == "range":
            r1, r2, r3 = st.columns([2, 2, 1])
            step = 1 if row["kind"] == "int" else None
            fmt = None if row["kind"] == "int" else "%g"
            with r1:
                entry["low"] = st.number_input(f"{name}: from", value=None, step=step, format=fmt,
                                               key=_k(f"low.{name}", model, root), placeholder="from",
                                               label_visibility="collapsed")
            with r2:
                entry["high"] = st.number_input(f"{name}: to", value=None, step=step, format=fmt,
                                                key=_k(f"high.{name}", model, root), placeholder="to",
                                                label_visibility="collapsed")
            with r3:
                entry["log"] = st.checkbox("log", key=_k(f"log.{name}", model, root),
                                           help="Draw on a logarithmic scale (both ends above 0).")
    return entry


def _value_input(root: str, model: str, row: dict) -> t.Any:
    """One fixed value's widget, starting at the setting's default where it has one: set as the widget's state
    (``pane.start``), never also as its ``value=`` or ``index=`` (Streamlit warns of both)."""
    name, kind, default = row["name"], row["kind"], row["default"]
    field = f"value.{name}"
    if kind == "choice":
        choices = list(row["choices"])
        if default in choices:
            return st.selectbox(name, choices, key=_start(field, model, root, default), label_visibility="collapsed")
        return st.selectbox(name, choices, index=None, key=_k(field, model, root), label_visibility="collapsed")
    if kind == "bool":
        return st.selectbox(name, [False, True], key=_start(field, model, root, bool(default)),
                            label_visibility="collapsed")
    if kind in ("int", "float"):
        start = default if isinstance(default, (int, float)) and not isinstance(default, bool) else None
        # With a default the widget starts at it and cannot be emptied, as before; without one it starts empty.
        empty = {"value": None} if start is None else {}
        value = st.number_input(name, step=1 if kind == "int" else None, format=None if kind == "int" else "%g",
                                key=_k(field, model, root) if start is None else _start(field, model, root, start),
                                label_visibility="collapsed",
                                placeholder="needs your decision" if row["required"] else "none", **empty)
        return None if value is None else (int(value) if kind == "int" else float(value))
    text = st.text_input(name, key=_start(field, model, root, json.dumps(default)), label_visibility="collapsed",
                         help="Written as JSON: a number, a word in quotes, true, false, null, a list or a mapping.")
    values = compose.parameter_values(text)
    return values[0] if len(values) == 1 else (values or None)


def _values_input(root: str, model: str, row: dict) -> list:
    name = row["name"]
    key = _k(f"values.{name}", model, root)
    if row["kind"] in ("choice", "bool"):
        options = list(row["choices"]) if row["kind"] == "choice" else [False, True]
        return list(st.multiselect(name, options, key=key, label_visibility="collapsed",
                                   placeholder="the values to try"))
    return compose.parameter_values(st.text_input(name, key=key, label_visibility="collapsed",
                                                  placeholder="the values to try, separated by commas"))


__all__ = ["Settings", "render"]
