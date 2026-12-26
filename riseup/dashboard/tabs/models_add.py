"""Models ▸ add a model: which kind of model, which model, what exactly it reads, and its hyperparameters.

**It renders; it decides nothing.** The models offered are those the registry declares for the question's task kind
(``compose.models_for``, ``compose.clustering_models``), each listed one that cannot run on this dataset with the
reason ``registry.check_fit`` gives (``experiments.design.unavailable``). A model is chosen in two steps: which kind of model (a trivial baseline, classical machine learning on a table
of features, deep learning on the recording itself, ``viz.views.models_view.model_kind``, or a foundation model for
time series, :func:`render_add_foundation`, offered where a readout reads the study's label), that no other kind is
built said under them, never an option (``models_view.PLANNED_KINDS_WORDS``), then the model by its plain name
(``models_view.MODEL_WORDS``); a clustering, which has no trivial baseline to add here, in one. The inputs are written
in the source grammar ``models.data.tabular.parse_source`` reads (``compose.source_text``); a feature set offers only
the families it can compute (``models_view.families_offered`` on its ``config.json``, read through
``cache.feature_sets``), and none
picked is still to choose; a demographics role offers only the participants columns of a kind it reads
(``models_view.demographic_columns``, on ``compose.demographics_roles``), likely ones first; a night set's measures
and summaries are named in words (``models_view.night_option``, ``models_view.NIGHT_STATISTIC_WORDS``), a measure the
dataset's nights hold no value of is not offered (``cache.night_columns_without_values``, measured on its table), and
a night set half chosen is still to choose, never dropped (``models_view.night_set_missing``). A model that
reads something with nothing chosen yet says so (``models_view.inputs_missing``); one whose nights of sleep ask a
summary another model asks from another number of nights says so, naming that model, and is not added until they
agree (``compose.night_conflicts``, ``models_view.night_conflict_words``: what two models ask alike is shared by the
experiment itself, ``compose.disjoint_inputs``); and its hyperparameters are
checked only once it has an input and the panes above have given what the check needs
(``models_view.check_waits``: ①'s answer under nested cross-validation), each still to give listed with what is
still to choose. Under the demographics pickers, always, which column to choose and why one recorded because of the
illness is not one (``models_view.DEMOGRAPHIC_PROXY_WORDS``). A model's parameters and their domains are given in
:mod:`riseup.dashboard.tabs.models_settings`, through the experiment's own gate. A clustering model's name is asked
after its hyperparameters, suggested free by ``viz.views.models_view.free_name`` (with its number of clusters once
its learner's own name is taken), so one learner can be added once per number of clusters, as Describe compares them.
*Rung* and *floor* are the spec's words; the page says *model* and
*trivial baseline*.
"""

from __future__ import annotations

import typing as t

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import pane
from riseup.dashboard.tabs import models_settings
from riseup.experiments import compose
from riseup.experiments import design as design_reads
from riseup.viz.views import foundation as foundation_view
from riseup.viz.views import models_view
from riseup.viz.views import study_design as study_design_view

PREFIX = "riseup.models"
_KEY = f"{PREFIX}.add"
_EXPERIMENTS_CHOICE = "the experiment's choice"
#: The name the clustering's trivial baseline (its floor) takes in the experiment (``riseup.dashboard.tabs.models``),
#: never a model's.
_CLUSTERING_RESERVED: tuple[str, ...] = ("dummy",)


def _k(name: str, root: str) -> str:
    return pane.choice(PREFIX, f"{_KEY}.{name}.{root}")


def _start(name: str, root: str, value: t.Any) -> str:
    """:func:`_k` for a widget starting at ``value``, set as its state (``pane.start``), never as its default too."""
    return pane.start(PREFIX, f"{_KEY}.{name}.{root}", value)


def _b(name: str, root: str) -> str:
    return f"{_KEY}.do.{name}.{root}"


def _offered(root: str, filesystem, models: dict[str, dict], epoch_length_s: int) -> tuple[list[str], dict[str, str]]:
    """The models that can run here, and why each other one cannot (in words)."""
    channels = list(cache.sweepable_signals(root, epoch_length_s, filesystem))
    reasons = design_reads.unavailable(models, channels=channels, epoch_length_s=epoch_length_s)
    blocked = {m: models_view.UNAVAILABLE_WORDS.get(r, r) for m, r in reasons.items() if r is not None}
    return [m for m in models if m not in blocked], blocked


def _say_blocked(blocked: dict[str, str]) -> None:
    if blocked:
        st.caption("Not offered on this dataset: " + "; ".join(
            f"**{models_view.model_option(m)}**, because {why}" for m, why in blocked.items()) + ".")


def _add_button(root: str, name_key: str, settings: models_settings.Settings | None, *, rungs: dict, name: str,
                reserved: t.Collection[str] = (), missing: t.Sequence[str] = ()) -> bool:
    if missing:
        st.caption("Still to choose: " + ", ".join(missing) + ".")
    ready = settings is not None and settings.refusal is None and not missing
    if not st.button("Add this model", key=_b(name_key, root), type="primary", disabled=not ready):
        return False
    if not name or name in rungs or name in reserved:
        st.error("Give the model a name no other model in the experiment has (letters, digits, '.', '_' or '-').")
        return False
    return True


def _still(missing: t.Sequence[str], settings: models_settings.Settings | None) -> list[str]:
    """What the form still needs before *Add this model*: what is still to choose, then its hyperparameters where
    they are not all given, or are refused."""
    out = list(missing)
    if settings is None:
        if not out:
            out.append(models_view.ADD_WAIT_SETTINGS)
    elif settings.refusal is not None:
        out.append(models_view.ADD_WAIT_REFUSED)
    return out


def _added(kind_key: str) -> None:
    """A model was added: the form goes back to its first question (the kind chosen is forgotten, each model's own
    choices kept), so the card adding a model does not go on showing the one just added; then the page is drawn
    again with the model on its card."""
    pane.forget(PREFIX, kind_key)
    st.rerun()


def render_add(root: str, filesystem, task: dict, target_kind: str, kind: str, rungs: dict, night_sets: dict, *,
               protocol: str, inner: str | None, metric: str | None, embedding_sets: dict) -> list[str]:
    """The form adding a model to a classification or a regression: its kind, then the model by its name. A
    foundation model is offered where a readout reads the study's label (``viz.views.foundation.offered`` on
    ``compose.READOUT_FIXED``'s target kinds). Returns what is still to choose before the model can be added, in
    words (none: it can), which its card says at its top."""
    models = compose.models_for(kind)
    epoch_length_s = int(task["unit"]["epoch_length_s"])
    offered, blocked = _offered(root, filesystem, models, epoch_length_s)
    kinds = models_view.kinds_offered(models,
                                      foundation=foundation_view.offered(target_kind, tuple(compose.READOUT_FIXED)))
    kind = st.radio(models_view.KIND_QUESTION, list(kinds), index=None, key=_k("kind", root),
                    format_func=lambda k: models_view.KIND_WORDS.get(k, k),
                    captions=models_view.kind_captions(kinds, epoch_length_s=epoch_length_s))
    st.caption(models_view.PLANNED_KINDS_WORDS)
    if kind is None:
        return [models_view.ADD_WAIT_KIND]
    if kind == foundation_view.KIND:
        return render_add_foundation(root, filesystem, task, target_kind, rungs, embedding_sets, protocol=protocol,
                                     inner=inner)
    of_kind = [m for m in offered if models_view.model_kind(models[m]) == kind]
    model = st.selectbox("Model", of_kind, index=None, key=_k(f"model.{kind}", root),
                         placeholder="Choose a model" if of_kind else "None can run on this dataset",
                         format_func=models_view.model_option)
    _say_blocked({m: why for m, why in blocked.items() if models_view.model_kind(models[m]) == kind})
    if model is None:
        return [models_view.ADD_WAIT_MODEL]
    line = models_view.model_line(model, level=task.get("level"))
    if line:
        st.caption(line)
    name = st.text_input("Its name in the experiment", key=_start(f"name.{model}", root, model)).strip()
    sources: list[str] = []
    channels: list[str] = []
    missing: list[str] = []
    gate: list[str] = []
    night_set = None
    unit = task["unit"]
    reads_nothing = kind == models_view.KIND_BASELINE
    st.markdown(f"**{models_view.NOTHING_READ_HEADING if reads_nothing else models_view.INPUTS_HEADING}**")
    if reads_nothing:
        st.caption(models_view.NOTHING_READ_WORDS)
    elif kind == "table":
        sources, night_set, missing, gate = render_table_inputs(root, filesystem, task, model)
        st.caption(models_view.TABLE_LOSS_WORDS)
    else:
        options = cache.sweepable_signals(root, int(unit["epoch_length_s"]), filesystem)
        channels = st.multiselect(foundation_view.MEASURES_LABEL, list(options), key=_k(f"channels.{model}", root),
                                  format_func=foundation_view.measure_option)
    nothing_yet = models_view.inputs_missing(kind, [*gate, *channels])
    if nothing_yet and not models_view.night_set_begun(missing):  # nights half chosen: said in their own words
        missing.insert(0, nothing_yet)
    if night_set is not None:
        # The one clash between two models' inputs the experiment cannot compose away (``compose.disjoint_inputs``
        # shares what two models ask alike): one summary of a measure asked from two numbers of nights. Said here,
        # before the model is added, naming the other model; the library would refuse it at the check.
        clash = models_view.night_conflict_words(
            compose.night_conflicts({**rungs, name: {"sources": [f"nights:{night_set[0]}"]}},
                                    {**night_sets, night_set[0]: night_set[1]}), model=name, adding=True)
        if clash:
            st.warning(clash, icon="⚠️")
            missing.append(models_view.NIGHTS_CONFLICT_MISSING)
    waits = models_view.check_waits(protocol, inner)
    missing += waits
    settings = models_settings.render(root, model, task=task, protocol=protocol, inner=inner,
                                      sources=gate, channels=channels, metric=metric,
                                      check=nothing_yet is None and not waits,
                                      night_sets=None if night_set is None else dict([night_set]))
    if _add_button(root, "go", settings, rungs=rungs, name=name, missing=missing):
        rungs[name] = compose.rung_body(model, sources=sources, channels=channels, params=settings.params,
                                        search=settings.search, early_stopping_on=settings.early_stopping_on)
        if night_set is not None:
            night_sets[night_set[0]] = night_set[1]
        _added(_k("kind", root))
    return _still(missing, settings)


def render_add_foundation(root: str, filesystem, task: dict, target_kind: str, rungs: dict,
                          embedding_sets: dict, *, protocol: str, inner: str | None) -> list[str]:
    """The form adding a foundation model: every model of the catalogue, offered or listed with
    why it cannot run here, or under the experiment's design (``protocol``, ①'s ``inner``; the loader's rule, asked
    through ``cache.foundation_design_refusals``), and what would unlock it; the chosen one's card; the measures it
    reads, nothing preselected; what RISE UP does with them, read only. Adding it writes its embedding set and the
    rung reading it (``compose.embedding_set``, ``compose.readout_body``), both named by the model's catalogue key: one
    per model in an experiment. Every sentence is ``viz.views.foundation``'s, from the model's facts and the study's
    windows."""
    unit = task["unit"]
    epoch_length_s, length = int(unit["epoch_length_s"]), int(unit["length"])
    slots = foundation_view.slots_of(epoch_length_s, length)
    models = cache.foundation_models()
    too_long = cache.foundation_too_long(epoch_length_s, length)
    missing_library = cache.foundation_library_missing()
    by_design = cache.foundation_design_refusals(protocol, inner, target_kind)
    options = cache.sweepable_signals(root, epoch_length_s, filesystem)
    refused = {key: foundation_view.not_offered_words(model, slots=slots, epoch_length_s=epoch_length_s,
                                                      too_long=too_long.get(key, False),
                                                      library_missing=missing_library.get(key, False),
                                                      measures=list(options), design_refusal=by_design.get(key))
               for key, model in models.items()}
    offered = [key for key in models if refused[key] is None]
    key = st.selectbox("Model", offered, index=None, key=_k("model.foundation", root),
                       placeholder="Choose a model" if offered else "None can run on this study",
                       format_func=lambda k: foundation_view.option(models[k]))
    for other, why in refused.items():
        if why is not None:
            st.caption(f"**{foundation_view.option(models[other])}**: {why}")
    if key is None:
        return [models_view.ADD_WAIT_MODEL]
    model = models[key]
    learner, grid = compose.READOUT_FIXED[target_kind]
    st.caption(foundation_view.gives_words(model, learner=learner))
    with st.expander(foundation_view.card_heading(model)):
        st.markdown(foundation_view.card_markdown(
            model, slots=slots, readouts={kind: fixed[0] for kind, fixed in compose.READOUT_FIXED.items()}))
    if not cache.foundation_weights_here().get(key, False):
        st.info(foundation_view.weights_words(model, governed=guards.is_governed_root(root)), icon=":material/download:")
    st.markdown(f"**{models_view.INPUTS_HEADING}**")
    channels = st.multiselect(foundation_view.MEASURES_LABEL, foundation_view.measures_for(model, options),
                              key=_k(f"channels.foundation.{key}", root),
                              format_func=foundation_view.measure_option)
    for words in (foundation_view.unscored_window_words(model), foundation_view.as_recorded_words(model),
                  foundation_view.gap_words(model), foundation_view.resample_words(model, slots=slots)):
        if words:
            st.caption(words)
    (setting, values), = grid.items()
    st.caption(foundation_view.regularisation_words(model, setting=setting, values=values))
    missing = [] if channels else [models_view.INPUTS_MISSING]
    missing += models_view.check_waits(protocol, inner)  # as for every kind: ① answered first under nested CV
    if key in rungs:  # a set a removed model left behind is replaced on adding it again
        st.caption(f"{model.name} is already in the experiment: remove it first to add it again.")
        missing.append("a model not already in the experiment")
    if missing:
        st.caption("Still to choose: " + ", ".join(missing) + ".")
    if st.button("Add this model", key=_b("foundation.go", root), type="primary", disabled=bool(missing)):
        embedding_sets[key] = compose.embedding_set(key, channels=channels)
        rungs[key] = compose.readout_body(target_kind, key)
        _added(_k("kind", root))
    return missing


def render_add_clustering(root: str, filesystem, task: dict, protocol: str, rungs: dict, *, inner: str | None,
                          metric: str | None) -> list[str]:
    """The form adding a clustering model: one step, since every clustering model reads a table of features and its
    trivial baseline is asked above the list, not added here. Returns what is still to choose, as
    :func:`render_add` does."""
    models = {key: d for key, d in compose.clustering_models(protocol).items() if not d["floor"]}
    offered, blocked = _offered(root, filesystem, models, int(task["unit"]["epoch_length_s"]))
    model = st.selectbox("Model", offered, index=None, key=_k("cl.model", root), placeholder="Choose a model",
                         format_func=models_view.model_option,
                         help="k-means and a Gaussian mixture can put new people in their clusters; Ward only "
                              "describes the people it was fitted on, so it is offered under Describe.")
    _say_blocked(blocked)
    if model is None:
        return [models_view.ADD_WAIT_MODEL]
    line = models_view.model_line(model, level=task.get("level"))
    if line:
        st.caption(line)
    st.markdown(f"**{models_view.INPUTS_HEADING}**")
    sources, _, missing, gate = render_table_inputs(root, filesystem, task, model, nights=False,
                                                    demographic_baseline=False)
    nothing_yet = models_view.inputs_missing("table", gate)
    if nothing_yet:
        missing.insert(0, nothing_yet)
    waits = models_view.check_waits(protocol, inner)
    missing += waits
    settings = models_settings.render(root, model, task=task, protocol=protocol, inner=inner, sources=gate,
                                      channels=(), metric=metric, check=nothing_yet is None and not waits,
                                      clustering=True)
    chosen_by = None
    if protocol != "descriptive" and settings is not None and settings.search is not None:
        options = [_EXPERIMENTS_CHOICE, *compose.clustering_selection_metrics(labelled=False)]
        pick = st.selectbox(models_view.OWN_SCORE_LABEL, options, key=_k(f"cl.chosen_by.{model}", root),
                            format_func=lambda o: o if o == _EXPERIMENTS_CHOICE else models_view.metric_option(o),
                            help=models_view.OWN_SCORE_HELP)
        chosen_by = None if pick == _EXPERIMENTS_CHOICE else pick
    # The name comes after the settings, so the one suggested can carry the number of clusters typed; each
    # suggestion is a widget of its own, so a new one appears once the last is taken or the number changes.
    suggested = models_view.free_name(model, [*rungs, *_CLUSTERING_RESERVED],
                                      None if settings is None else settings.params)
    name = st.text_input("Its name in the experiment",
                         key=_start(f"cl.name.{model}.{suggested}", root, suggested)).strip()
    if _add_button(root, "cl.go", settings, rungs=rungs, name=name, reserved=_CLUSTERING_RESERVED, missing=missing):
        rungs[name] = compose.clustering_rung_body(model, sources=sources, params=settings.params,
                                                   search=settings.search, chosen_by=chosen_by)
        st.rerun()
    return _still(missing, settings)


class ChosenInputs(t.NamedTuple):
    """A table model's inputs as the form holds them.

    ``sources`` and ``night_set`` are what the model is added with; ``missing`` what is still to choose; ``gate`` the
    sources the settings' gate reads it with meanwhile: the same, but a feature set chosen with no family yet named
    whole, so the settings are checked while the families are still to choose (no family is ever added for the
    reader).
    """

    sources: list[str]
    night_set: tuple | None
    missing: list[str]
    gate: list[str]


def _set_config(root: str, filesystem, store: str) -> dict | None:
    """A feature set's ``config.json`` (``cache.feature_sets``: the listing Explore reads), or ``None``."""
    return next((dict(s.config) for s in cache.feature_sets(root, filesystem) if s.slug == store), None)


def render_table_inputs(root: str, filesystem, task: dict, model: str, *, nights: bool = True,
                        demographic_baseline: bool = True) -> ChosenInputs:
    """A table model's inputs: a feature set (the families it can compute; its windows' quality measures),
    demographics, and (``nights``) a night set. A composed clustering takes no night set (its spec form holds none).
    ``demographic_baseline``: say under the demographics that age and sex alone make a demographic baseline (a model
    with labels to follow; not a clustering)."""
    unit = task["unit"]
    sources: list[str] = []
    missing: list[str] = []
    pending: list[str] = []
    windows = (root, int(unit["epoch_length_s"]), int(unit["length"]), int(unit["step_size"]),
               int(unit["max_gap_days"]), filesystem)
    # A set a model refuses is listed too, marked, and refused once chosen, so one chosen before it was refused (or
    # in an opened experiment) stays on screen, saying why.
    refused = cache.refused_unit_feature_sets(*windows)
    stores = [*cache.unit_feature_sets(*windows), *refused]
    families = compose.feature_families()
    c1, c2 = st.columns(2)
    with c1:
        store = st.selectbox("Feature set", stores, index=None, key=_k(f"store.{model}", root),
                             placeholder="No feature set" if stores else "None has these windows",
                             format_func=lambda s: models_view.store_option(s, refused.get(s)))
    if store in refused:
        st.warning(study_design_view.refused_set_words(refused[store]), icon="⚠️")
        missing.append(models_view.REFUSED_SET_MISSING)
        store = None
    config = None if store is None else _set_config(root, filesystem, store)
    offered, unavailable = models_view.families_offered(list(families), design_reads.circadian_families(), config)
    with c2:
        # Keyed by the set too: another set may offer other families.
        picked = st.multiselect("Its families", offered, key=_k(f"families.{model}.{store}", root),
                                disabled=store is None,
                                help="descriptive: mean, sd, cv; cosinor and nonparametric: the daily rhythm. Only "
                                     "the families this set can compute are offered.")
    if unavailable:
        st.caption(unavailable)
    errors = []
    if store is not None:
        if picked:
            try:
                sources.append(compose.source_text("features", name=store, families=picked))
            except ValueError as error:
                errors.append(str(error))
        else:
            missing.append(models_view.FAMILIES_MISSING)
            pending.append(compose.source_text("features", name=store))
        if st.checkbox(models_view.QUALITY_LABEL, key=_k(f"qc.{model}", root)):
            sources.append(compose.source_text("window_qc", name=store))
        st.caption(models_view.quality_words(config))
    roles = compose.demographics_roles()
    kinds = cache.participant_column_kinds(root, filesystem)
    made_from = cache.label_source_columns(root, task["task"], task.get("labelling"), filesystem)
    offered = models_view.demographic_columns(kinds, roles, made_from=made_from)
    pickers_help = models_view.demographic_help(roles)
    d1, d2, d3 = st.columns(3)
    with d1:
        age_role = st.selectbox("Demographics: age as", ["age", "birth_year"], index=None,
                                key=_k(f"age_role.{model}", root), placeholder="No age",
                                format_func=models_view.DEMOGRAPHIC_ROLE_WORDS.get)
    age_columns = offered.get(age_role, []) if age_role else []
    with d2:
        # Keyed by the role too: each role offers the columns of the kinds it reads.
        age_column = st.selectbox("from the column", age_columns, index=None,
                                  key=_k(f"age.{model}.{age_role}", root),
                                  disabled=age_role is None, help=pickers_help,
                                  placeholder=("Choose a column" if age_columns or age_role is None
                                               else models_view.demographic_none_words(age_role, roles, kinds=kinds,
                                                                                       made_from=made_from)))
    with d3:
        sex_columns = offered.get("sex", [])
        sex_column = st.selectbox("Sex from", sex_columns, index=None, key=_k(f"sex.{model}", root),
                                  help=pickers_help,
                                  placeholder=("No sex" if sex_columns
                                               else models_view.demographic_none_words("sex", roles, kinds=kinds,
                                                                                       made_from=made_from)))
    st.caption(models_view.demographic_words(made_from))
    st.caption(models_view.DEMOGRAPHIC_PROXY_WORDS)
    if demographic_baseline:
        st.caption(models_view.DEMOGRAPHIC_BASELINE_WORDS)
    picked_roles = {**({age_role: age_column} if age_role and age_column else {}),
                    **({"sex": sex_column} if sex_column else {})}
    if picked_roles and set(roles) >= set(picked_roles):
        try:
            sources.append(compose.source_text("demographics", roles=picked_roles))
        except ValueError as error:
            errors.append(str(error))
    night_set = None
    if nights:
        # What the study's windows and the dataset let a night set ask: what planning would refuse is left out of
        # the lists, with the reason under them (a multiselect cannot grey one option), and the number box stops at
        # the most a window holds (``trim_nights`` has already cut what was chosen before the study changed).
        limits, on_root = compose.night_set_limits(int(unit["length"])), cache.night_root(root, filesystem)
        empty = cache.night_columns_without_values(root, filesystem)
        columns, statistics = _night_choices(limits, on_root, empty)
        n1, n2, n3 = st.columns([2, 2, 1])
        with n1:
            night_columns = st.multiselect("Nights: measures", columns, key=_k(f"nights.{model}", root),
                                           format_func=models_view.night_option,
                                           help="Each window's nights of sleep, summarised.")
        with n2:
            night_stats = st.multiselect("summarised by", statistics, key=_k(f"night_stats.{model}", root),
                                         format_func=lambda v: models_view.NIGHT_STATISTIC_WORDS.get(v, v),
                                         disabled=not night_columns)
        with n3:
            min_nights = st.number_input("from at least (nights)", min_value=1, max_value=limits.max_min_nights,
                                         step=1, value=None, key=_k(f"min_nights.{model}", root),
                                         disabled=not night_columns, placeholder="needs your decision",
                                         help=models_view.night_min_help(limits.max_min_nights))
        for words in (models_view.night_columns_left_out_words(on_root.unusable),
                      models_view.night_columns_empty_words([c for c in empty if c not in on_root.unusable]),
                      models_view.night_statistics_left_out_words(limits.refused_statistics)):
            if words:
                st.caption(words)
        if on_root.problem:
            st.warning(f"{models_view.NIGHTS_UNREADABLE_WORDS}\n\n{on_root.problem}", icon="⚠️")
        clock_words = models_view.night_clock_words(night_columns)
        if clock_words:
            st.caption(clock_words)
        # A night set is added whole or not at all: one half chosen is still to choose, never dropped silently.
        missing += models_view.night_set_missing(night_columns, night_stats, min_nights)
        if night_columns and night_stats and min_nights:
            set_name = f"{model}_nights"
            night_set = (set_name, {"columns": list(night_columns), "statistics": list(night_stats),
                                    "min_nights": int(min_nights)})
            sources.append(compose.source_text("nights", name=set_name))
    for error in errors:
        st.error(error)
    return ChosenInputs(sources, night_set, missing, [*pending, *sources])


def _night_choices(limits, on_root, empty: t.Collection[str]) -> tuple[list[str], list[str]]:
    """The measures and the summaries a night set is offered: the library's (``compose.night_choices``) but the
    measures the dataset declares unusable or holds no value of (``models_view.night_columns_offered``) and the
    summaries the study's windows cannot give."""
    columns, statistics = compose.night_choices()
    return (models_view.night_columns_offered(columns, unusable=on_root.unusable, empty=empty),
            [s for s in statistics if s not in limits.refused_statistics])


def trim_nights(root: str, filesystem, task: dict) -> None:
    """Cut what the add form holds for a night set down to what the study's windows and the dataset now allow: a
    summary or a measure no longer offered is dropped, a *from at least* above the most a window holds is lowered
    to it. **It draws nothing**: the tab calls it before any widget is drawn (its answer phase), so a value chosen
    before Study design's windows changed never reaches a widget that no longer offers it."""
    limits, on_root = compose.night_set_limits(int(task["unit"]["length"])), cache.night_root(root, filesystem)
    columns, statistics = _night_choices(limits, on_root, cache.night_columns_without_values(root, filesystem))
    ss = st.session_state
    for key in pane.choices(PREFIX):
        if not key.endswith(f".{root}") or ss.get(key) is None:
            continue
        if key.startswith(f"{_KEY}.night_stats."):
            kept = [s for s in ss[key] if s in statistics]
        elif key.startswith(f"{_KEY}.nights."):
            kept = [c for c in ss[key] if c in columns]
        elif key.startswith(f"{_KEY}.min_nights."):
            kept = min(int(ss[key]), limits.max_min_nights)
        else:
            continue
        if kept != ss[key]:
            ss[key] = kept


__all__ = ["ChosenInputs", "render_add", "render_add_clustering", "render_table_inputs", "trim_nights"]

