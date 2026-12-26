"""A table model's input: one row of named columns per unit.

A table model (``models/tabular/``) reads, for each unit of a task -- one person's
window of *L* days -- a row of numbers. This module builds that table from
named **sources**, each a set of columns joined on the unit key
(``participant_id``, ``window_start``, ``window_end``)::

    features:E3600_L7_S7_steps[nonparametric,descriptive]   two families of a feature store
    features:E3600_L7_S7_hr_avg[cosinor]                    one family of another
    window_qc:E3600_L7_S7_steps                             the store's coverage and wear columns
    demographics[birth_year=year_of_birth,sex=sex_at_birth] age at the unit, sex (the columns named)
    calendar                                                month, year, days since the first recorded day
    embeddings:chronos2                                     an embedding set of the experiment spec, resolved to its run
    embeddings:predict-<hash>                               a foundation model's embedding run, pinned by its id
    covariates:clinical                                     a covariate set of the experiment spec, read per unit
    nights:sleep                                            a night set of the experiment spec: each unit's nights

:func:`assemble` turns a units table's **observation columns** and a list of
sources into :class:`TableInputs`: the table, its column names, and which units
hold no value from each source (the second of *Two rules*, below). It is
refused a target column (a
fit never receives the targets of the rows it predicts, and the table is
assembled over every unit, predicted ones included); the **missing report** per
class is computed by whoever holds the targets
(:meth:`TableInputs.missing_by_class`).

The sources
-----------
``features:<slug>[families and columns]``
    The windowed features of ``<root>/features/<slug>/`` (``io/features.py``).
    The bracket names families among :data:`FEATURE_FAMILIES` -- ``cosinor``,
    ``nonparametric`` (IS, IV, L5, M10, RA and the onsets) and ``descriptive``
    (mean, sd, cv) -- and columns of those families, each on its own
    (``[IS,IV,mean]``, ``[nonparametric,mean]``); without a bracket, all three
    families. The source's columns are the named families' (sorted, each in its
    order), then the named columns in the feature table's order; a column named
    twice, or named beside its family, is refused. **The two circadian families
    are gated by the same store's ``qc_pass``** (missing where it is False), a
    circadian column named on its own as its family is, so a recipe reading
    its families from two stores gates each family by its own store
    (``docs/developer/preprocessing/user-guide/methods/rhythmometry.md``). The
    descriptive family has its own gate, applied by the sweep. Columns are named
    ``<signal>__<feature>`` (``steps__IS``), so two stores never collide.
    Circular columns (the acrophase and the onsets, in hours) are passed as
    they are, which a tree model handles and a linear one does not.
``window_qc:<slug>``
    The same store's window-QC columns that describe coverage and wear --
    :data:`WINDOW_QC_FEATURES` -- named ``<signal>__qc__<column>``: the
    **missingness-only** rung's input. Not ``n_epochs_implausible``, which counts
    readings above a value bound and so carries information about the values.
``demographics[birth_year=<column>,sex=<column>]`` or ``demographics[age=<column>,sex=<column>]``
    From the root's supplied ``participants`` file, **naming its columns**
    (a bare ``demographics`` is refused, since no column name
    is universal). Either role may be named alone (:data:`DEMOGRAPHICS_FORMS`):
    ``demographics[age=<column>]`` asks what age alone
    gives a task whose target is sex, and the reverse. A source never reads the
    participants column its task's label file was built from
    (:func:`demographics_reading_target`, refused at planning). ``age`` (the unit's start year minus the ``birth_year``
    column, which may hold a date of birth, its year then used; or the
    ``age`` column as recorded) and ``sex__<value>``, one indicator per value of
    the ``sex`` column among the units' participants. **Which participants
    row a unit reads** is decided per unit and per column, ignoring null values
    (:data:`DEMOGRAPHICS_LOOKUP`): by the unit's session, when the file has
    ``session_id`` and a row of that session holds a value (several such rows:
    the last by ``timestamp`` where the file has one, else several distinct
    values are refused); else by time, when the file has
    ``timestamp`` (the last row at or before ``window_start``, or the earliest
    if every row is later); else the person's one value; else missing. A
    person with several distinct values reaching the person rule is refused,
    naming the cause -- **unless the file has a row for the unit's own
    session**, holding no value for the column: that unit takes the person's
    one value, or is missing when there are several, and is never refused (a
    visit with ``age`` left blank). How many units each rule resolved
    is recorded beside the experiment, outside every identity
    (:data:`DEMOGRAPHICS_LOOKUP_COUNTS`), so a reader sees how many units read
    a row dated after their start, or a value not their session's. A
    participant absent from the file, or with no value, gets missing age and no
    indicator set, so **missing inputs are counted per role**
    (``<source>[<role>]`` in the missing report:
    ``demographics[age=age,sex=sex][sex]``): a unit with no ``sex`` has every
    indicator 0, which no value of the table shows, and a person the file
    lacks is counted under every role. A named column with no value for any
    unit is refused. **Each
    role reads the column kinds that fit it** (:data:`DEMOGRAPHICS_KINDS`, the
    participants file's own kinds): ``age`` a number, ``birth_year`` a number or a
    date, ``sex`` a category (``Levels``), a boolean or text; a column of another
    kind, such as an ``age`` in bands described by ``Levels``, is refused with
    the remedy rather than read as missing.
``calendar``
    ``month_sin``/``month_cos`` (the start month on a circle), ``year`` and
    ``days_since_first_day`` (days from the participant's first recorded day in
    the coverage table to the unit's start): the **calendar-only** rung's input,
    a negative control.
``embeddings:<set>`` or ``embeddings:<run id>``
    A complete embedding run's table (``io/runs.read_embeddings``: the unit key
    plus ``emb_0 … emb_{d-1}``, written by ``models/foundation/cache``), the
    columns kept as named. ``<set>`` is an embedding set the experiment spec
    declares (``embedding_sets``, ``models.experiment``), which planning
    resolves to its run (``models.experiment.embedding_plans``) and hands here
    as ``embedding_runs`` (:func:`embedding_run_of`); a name of the form of a
    run id (``predict-<h16>``) is that run, pinned. **A unit with no embedding is unscorable**, not
    imputed: an embedder gives no row to a window with a wholly unobserved
    channel, and a probe has no other input, so the fit leaves such a unit out
    and the scored rows carry it with a missing value, which ``analysis``
    counts.

``covariates:<set>``
    A covariate set the experiment spec declares (``covariate_sets``,
    ``models.experiment``): dated facts from outside the wearable record, from
    the root's supplied ``covariates`` table and its dictionary
    (``preprocessing.tables.covariates``). Each unit reads them **strictly
    before its first day** (``window_start``; ``covariates.as_of``): a
    measurement is its last value no older than the set's limit, an event 1 if
    recorded before, a count the rows in the window. Columns are named
    ``covariate__<name>``, each measurement followed by
    ``covariate__<name>__missing``. A unit whose person has no rows gets a
    missing measurement and 0 for events and counts, so **missing inputs are
    counted per measurement** (``<source>[<name>]`` in the missing report): an
    event or a count is never missing. The table is read once per experiment,
    for the names the sets use, and priced once (the key ``covariates``).

``nights:<set>``
    A night set the experiment spec declares (``night_sets``,
    ``models.experiment.NightSet``): columns of the canonical ``intervals``
    table (one row per night), each summarised over the unit's nights by the
    statistics the set names -- ``mean``, ``sd`` and ``n``, the count of usable
    nights -- through ``preprocessing.windowing.nights.summarise``, the one
    definition of which nights a unit holds (its own dates, its session, a
    night failing ``night_qc_pass`` left out) and of ``min_nights``. Columns are
    named ``night__<column>__<statistic>`` (``night__TST__mean``), so they never
    collide with another source's. **Availability is measured**: a named column
    no usable night of the units carries is refused as not available on this
    root (the PRV columns on a store with no raw pulse signal), and a statistic empty
    for every unit, though nights exist, is refused naming ``min_nights``. Missing
    inputs are counted **per column** (``<source>[<column>]``), by the column's
    first statistic other than ``n``; ``n`` itself is never missing. The table is
    read once per experiment, for the units' participants and the columns the
    sets name, and priced once (the key ``intervals``).

Two rules
---------
**The store must hold the task's units.** A feature store's windows are units
only if it was swept on the same grid: its ``config.json`` must give the task
spec's resolution, *L*, step, gap budget and session rule. A mismatch is
refused, naming what the store holds; so is a store that is not complete.

**A unit with no row is counted, never dropped.** A unit a source has no row
for gets missing values, and the missing report says how many, per source and
class (:meth:`TableInputs.missing_by_class`). A source giving several facts
counts each on its own, since a unit may hold one and not another: a
demographics source per role, a covariate set per measurement, a night set per
column. A share that differs between classes is itself a signal -- the one the
missingness-only rung exists to measure.

Every read is priced first: :func:`price_sources` sums the
files a source would read, from listings only, and :func:`assemble` refuses
above the byte budget. A source that cannot be priced is absent, and its own
reader refuses it, naming what is missing; it lifts no refusal of the priced
sources, whose bytes are then a lower bound of the read.

Pooling: one row per scoring key
--------------------------------
A **clustering** model sees one vector per
**scoring key** -- a person, a session or an occasion, the task's ``level`` --
not one per unit. :func:`pool` turns the assembled per-unit rows of a set of
units into that table, **after** :func:`assemble` and **before** the model,
leaving the per-unit table untouched. The pooling is a learner's choice
(:data:`POOLS`): ``mean`` gives each column's mean over the key's units that
have a value, under the column's name; ``mean_sd`` adds, after every mean, each
column's standard deviation across those units (``ddof=1``), named
``<column>__pooled_sd`` (:data:`POOLED_SD_SUFFIX`) so it is never read as the
store's within-window ``sd``, and computed only from at least
:data:`POOLED_SD_MIN_UNITS` units with a value, missing otherwise. **A key's
pooled value is missing only when none of its units has one**; the
missing mask is returned beside the table, so the imputation shares and the
missing-pattern diagnostic are read from it, and the model's own pipeline
imputes and standardises (``tabular.models._impute``), fitted on the round's
fit keys only. Each key is keyed by its participant, its first unit's
``window_start`` and its last unit's ``window_end``, the span its one
prediction carries, and counts its units (``n_units``).
"""

from __future__ import annotations

import dataclasses
import io
import re
import typing as t

import numpy as np
import pandas as pd

from riseup.models import schema as models_schema
from riseup.models.io import runs
from riseup.preprocessing import schema
from riseup.preprocessing.io import budget, canonical, features, paths, tree
from riseup.preprocessing.tables import participants as participants_table

__all__ = [
    "CALENDAR_COLUMNS",
    "DEMOGRAPHICS_FORMS",
    "DEMOGRAPHICS_LOOKUP",
    "DEMOGRAPHICS_LOOKUP_COUNTS",
    "COVARIATES_PRICE_KEY",
    "COVARIATE_PREFIX",
    "NIGHTS_PRICE_KEY",
    "NIGHT_PREFIX",
    "POOLED_SD_MIN_UNITS",
    "POOLED_SD_SUFFIX",
    "POOLS",
    "Pooled",
    "pool",
    "pooling_report",
    "CIRCADIAN_FAMILIES",
    "circadian_not_applicable_message",
    "REQUIRED_KINDS",
    "FEATURE_FAMILIES",
    "FEATURE_FAMILY_OF",
    "SOURCE_KINDS",
    "Source",
    "TableInputs",
    "UNIT_KEY",
    "WINDOW_QC_FEATURES",
    "assemble",
    "calendar_inputs",
    "check_store",
    "store_from_other_build",
    "store_unusable_signal",
    "covariate_columns",
    "demographics_lookup",
    "demographics_reading_target",
    "demographics_version",
    "embedding_run_of",
    "first_days",
    "check_intervals",
    "night_columns",
    "parse_source",
    "price_sources",
    "read_intervals_for",
]

#: The unit key every source joins on.
UNIT_KEY: list[str] = list(models_schema.UNIT_KEY)

#: The source kinds, in the order :func:`parse_source` knows them.
SOURCE_KINDS: tuple[str, ...] = ("features", "window_qc", "demographics", "calendar", "embeddings", "covariates",
                                 "nights")

#: The feature families of the windowed-feature table, as slices of
#: ``schema.WINDOWED_FEATURE_COLUMNS`` (``cosinor_transform`` is a label, not a feature).
FEATURE_FAMILIES: dict[str, tuple[str, ...]] = {
    "cosinor": tuple(
        c for c in schema.WINDOWED_FEATURE_COLUMNS if c.startswith("cosinor_") and c != "cosinor_transform"
    ),
    "nonparametric": ("IS", "IV", "L5", "L5_onset", "M10", "M10_onset", "RA"),
    "descriptive": ("mean", "sd", "cv"),
}

#: The families gated by their store's ``qc_pass``: set missing on a window whose
#: circadian columns are not usable, whatever the row holds (a ``DST_TRANSITION``
#: window keeps computed values but fails ``qc_pass``).
CIRCADIAN_FAMILIES: tuple[str, ...] = ("cosinor", "nonparametric")

#: The window-QC columns that describe coverage and wear: the missingness-only input.
WINDOW_QC_FEATURES: tuple[str, ...] = (
    "n_valid_hours", "valid_hours_fraction", "n_valid_days", "n_populated_profile_bins", "qc_pass",
)

#: The ``calendar`` source's columns, in order (:func:`calendar_inputs`).
CALENDAR_COLUMNS: tuple[str, ...] = ("month_sin", "month_cos", "year", "days_since_first_day")

#: The prefix of a covariate's column, so it never collides with another source's
#: (the balance report's data uses the same names).
COVARIATE_PREFIX: str = "covariate__"

#: The key under which :func:`price_sources` prices the covariates table: one
#: read per experiment, whatever the number of ``covariates`` sources.
COVARIATES_PRICE_KEY: str = "covariates"

#: The prefix of a night summary's column (``night__<column>__<statistic>``), so it never collides with another
#: source's.
NIGHT_PREFIX: str = "night__"

#: The key under which :func:`price_sources` prices the intervals table: one read per experiment, whatever the
#: number of ``nights`` sources.
NIGHTS_PRICE_KEY: str = "intervals"

#: The source kinds whose missing row makes a unit unscorable (no other input to fall back on).
REQUIRED_KINDS: tuple[str, ...] = ("embeddings",)

#: The role sets a ``demographics[...]`` source may name, each exactly: an age (as recorded, or from a year of
#: birth) with sex, or either alone (an age-only rung on a sex task, a sex-only one on an
#: age task).
DEMOGRAPHICS_FORMS: tuple[frozenset[str], ...] = (
    frozenset({"birth_year", "sex"}), frozenset({"age", "sex"}),
    frozenset({"age"}), frozenset({"birth_year"}), frozenset({"sex"}),
)

#: The participants-column kinds (``tables/participants.COLUMN_KINDS``) each
#: demographics role reads: ``age`` a number; ``birth_year`` a number (a year) or
#: a date (of birth); ``sex`` a category -- described by ``Levels``, a boolean,
#: or text (no ``Levels``: each value its own category). A column of any other
#: kind is refused (:func:`_check_role_kind`), never coerced to missing.
DEMOGRAPHICS_KINDS: dict[str, tuple[str, ...]] = {
    "age": (participants_table.NUMERIC,),
    "birth_year": (participants_table.NUMERIC, participants_table.DATETIME),
    "sex": (participants_table.CATEGORICAL, participants_table.BOOLEAN, participants_table.TEXT),
}

#: What turns a column into one a role reads, said in the refusal (:func:`_check_role_kind`).
_DEMOGRAPHICS_REMEDIES: dict[str, str] = {
    "age": ("give a column of ages Units (or Format 'number') in participants.json; an age in bands (Levels) is a "
            "category, from which no age is computed"),
    "birth_year": ("give a column of years Units (or Format 'number'), or a column of dates of birth Format 'date', "
                   "in participants.json"),
    "sex": "describe its codes under Levels in participants.json",
}

#: The rules a demographics value is looked up by, in order (module docstring):
#: each applies when the participants file has its column, ``person`` always.
DEMOGRAPHICS_LOOKUP: tuple[str, ...] = ("session", "time", "person")

_DEMOGRAPHICS = re.compile(r"^demographics\[(?P<pairs>[^\]]*)\]$")
_DEMOGRAPHICS_PAIR = re.compile(r"^(?P<role>[a-z_]+)=(?P<column>[A-Za-z0-9._-]+)$")
_DEMOGRAPHICS_HELP = ("'demographics[birth_year=<column>,sex=<column>]' or 'demographics[age=<column>,sex=<column>]', "
                      "or one of the roles alone ('demographics[age=<column>]', 'demographics[sex=<column>]'), "
                      "naming the participants file's columns (for example "
                      "'demographics[birth_year=year_of_birth,sex=sex_at_birth]')")

_SOURCE = re.compile(
    r"^(?P<kind>features|window_qc|embeddings|covariates|nights):(?P<name>[A-Za-z0-9._-]+)(?:\[(?P<bracket>[A-Za-z0-9_,]+)\])?$"
)

#: Each column a ``features`` source may name on its own -> its family (the families' members, disjoint).
FEATURE_FAMILY_OF: dict[str, str] = {c: f for f, cols in FEATURE_FAMILIES.items() for c in cols}


@dataclasses.dataclass(frozen=True)
class Source:
    """One parsed source.

    Attributes
    ----------
    kind : str
        One of :data:`SOURCE_KINDS`.
    name : str or None
        The feature store's slug, the embeddings run id, the covariate set's or
        the night set's name; ``None`` otherwise.
    families : tuple of str
        For ``features``: the families named, sorted (all three when the
        source has no bracket; empty when it names columns only).
    text : str
        The source as written, which is what an experiment records.
    columns : tuple of (str, str)
        For ``demographics``: role -> the participants file's column, sorted by
        role; empty otherwise.
    named : tuple of str
        For ``features``: the columns named on their own, in the feature
        table's order (``schema.WINDOWED_FEATURE_COLUMNS``); empty otherwise.
    """

    kind: str
    name: str | None
    families: tuple[str, ...]
    text: str
    columns: tuple[tuple[str, str], ...] = ()
    named: tuple[str, ...] = ()

    @property
    def feature_columns(self) -> list[str]:
        """A ``features`` source's columns before the ``<signal>__`` prefix: the families' (in
        :data:`FEATURE_FAMILIES` order, families sorted), then the named columns. Empty for another kind."""
        return [c for f in self.families for c in FEATURE_FAMILIES[f]] + list(self.named)

    @property
    def circadian_families(self) -> list[str]:
        """The circadian families (:data:`CIRCADIAN_FAMILIES`) a ``features`` source reads a column of, sorted."""
        return sorted({FEATURE_FAMILY_OF[c] for c in self.feature_columns
                       if FEATURE_FAMILY_OF[c] in CIRCADIAN_FAMILIES})


def parse_source(text: str) -> Source:
    """Read one source string (module docstring).

    Raises
    ------
    ValueError
        An unknown kind, a malformed name, a bracket item that is neither a
        family nor one of a family's columns, an item named twice, a column
        named beside its family, a bracket naming nothing, or a bracket on a
        source that takes none.
    """
    if not isinstance(text, str):
        raise ValueError(f"a source is a string, got {text!r}")
    if text == "calendar":
        return Source(kind=text, name=None, families=(), text=text)
    if text == "demographics":
        raise ValueError(f"the demographics source names the participants file's columns: {_DEMOGRAPHICS_HELP}")
    demographics = _DEMOGRAPHICS.fullmatch(text)
    if demographics is not None:
        pairs = [_DEMOGRAPHICS_PAIR.fullmatch(p.strip()) for p in demographics["pairs"].split(",")]
        if any(p is None for p in pairs):
            raise ValueError(f"source {text!r}: write {_DEMOGRAPHICS_HELP}")
        columns = {}
        for pair in pairs:
            if pair["role"] in columns:
                raise ValueError(f"source {text!r} names {pair['role']!r} twice; write {_DEMOGRAPHICS_HELP}")
            columns[pair["role"]] = pair["column"]
        if frozenset(columns) not in DEMOGRAPHICS_FORMS:
            raise ValueError(f"source {text!r} names {sorted(columns)}; write {_DEMOGRAPHICS_HELP}")
        return Source(kind="demographics", name=None, families=(), text=text, columns=tuple(sorted(columns.items())))
    match = _SOURCE.fullmatch(text)
    if match is None:
        raise ValueError(
            f"unknown source {text!r}; sources are 'features:<store>[families]', 'window_qc:<store>', "
            "'demographics[<role>=<column>,...]', 'calendar', 'embeddings:<set or run id>', 'covariates:<set>' and "
            "'nights:<set>'")
    kind, name, bracket = match["kind"], match["name"], match["bracket"]
    if bracket is not None and kind != "features":
        raise ValueError(f"source {text!r}: only a features source takes [families]")
    if kind == "features":
        if bracket is None:
            return Source(kind=kind, name=name, families=tuple(sorted(FEATURE_FAMILIES)), text=text)
        families, named = _bracket(text, bracket)
        return Source(kind=kind, name=name, families=families, text=text, named=named)
    return Source(kind=kind, name=name, families=(), text=text)


def _bracket(text: str, bracket: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """A features source's bracket read as (families sorted, columns in the feature table's order), or refused."""
    items = bracket.split(",")
    if not any(items) or "" in items:
        raise ValueError(f"source {text!r}: the bracket names nothing between two commas; name families "
                         f"{sorted(FEATURE_FAMILIES)} or their columns")
    unknown = [i for i in items if i not in FEATURE_FAMILIES and i not in FEATURE_FAMILY_OF]
    if unknown:
        raise ValueError(f"source {text!r}: unknown famil(ies) or column(s) {unknown}; the families are "
                         f"{sorted(FEATURE_FAMILIES)}, and their columns {list(FEATURE_FAMILY_OF)}")
    twice = sorted({i for i in items if items.count(i) > 1})
    if twice:
        raise ValueError(f"source {text!r} names {twice} twice")
    families = tuple(sorted(i for i in items if i in FEATURE_FAMILIES))
    covered = [i for i in items if i in FEATURE_FAMILY_OF and FEATURE_FAMILY_OF[i] in families]
    if covered:
        raise ValueError(f"source {text!r} names column(s) {covered} beside their family "
                         f"{sorted({FEATURE_FAMILY_OF[c] for c in covered})}, which gives them already")
    named = tuple(c for c in schema.WINDOWED_FEATURE_COLUMNS if c in items and c in FEATURE_FAMILY_OF)
    return families, named


@dataclasses.dataclass
class TableInputs:
    """The assembled table, and what it is made of.

    Attributes
    ----------
    frame : pandas.DataFrame
        :data:`UNIT_KEY` plus one float column per input column, one row per unit.
    columns : list of str
        The input columns, in order.
    absent : dict
        Missing-report label (the source text, or ``<source>[<name>]`` per
        demographics role, covariate measurement or night column) -> one flag
        per row of ``frame``, True where the unit has no value from it. No
        class: :meth:`missing_by_class` adds it from the units' targets, which
        the table never holds.
    provenance : list of dict
        Per source: its text and what it read (a store's configuration, a
        covariate or night set as given). A record, never hashed: what a fit
        run hashes about its inputs is ``models.experiment._store_provenance``'s.
    source_columns : dict
        Source text -> the columns it gave, so a rung reading some of the
        sources assembled takes only theirs (:meth:`select`).
    """

    frame: pd.DataFrame
    columns: list[str]
    absent: dict[str, np.ndarray]
    provenance: list[dict[str, t.Any]]
    source_columns: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    required: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)

    def scorable(self, units: pd.DataFrame, sources: t.Sequence[str] | None = None) -> np.ndarray:
        """Which of ``units`` every required source (:data:`REQUIRED_KINDS`) among ``sources`` has a row for.

        All True when no such source is read (:meth:`take` then refuses a unit
        outside the assembled table); otherwise such a unit is refused here, as
        in :meth:`take`, never read as unscorable.

        Raises
        ------
        ValueError
            A unit this table was not assembled for, when a required source is read.
        """
        names = [s for s in (self.required if sources is None else sources) if s in self.required]
        if not names:
            return np.ones(len(units), dtype=bool)
        flags = self.frame[UNIT_KEY].assign(**{f"_r{i}": self.required[n] for i, n in enumerate(names)})
        keyed = _rows_of(units, flags)
        out = np.ones(len(keyed), dtype=bool)
        for i in range(len(names)):
            out &= keyed[f"_r{i}"].to_numpy(dtype=bool)
        return out

    def missing_by_class(self, units: pd.DataFrame) -> pd.DataFrame:
        """The missing report: per label in order and per class (sorted), the units and those missing.

        Parameters
        ----------
        units : pandas.DataFrame
            :data:`UNIT_KEY` and ``target`` of the units the table was assembled
            over (any order): the fit side's view, holding the targets the table
            never sees.

        Returns
        -------
        pandas.DataFrame
            ``source``, ``target``, ``n_units``, ``n_missing``. Counts of
            individual-level data: kept with the experiment, exact; a floor
            applies only at an export step.

        Raises
        ------
        ValueError
            A row of the table with no unit in ``units``.
        """
        keyed = self.frame[UNIT_KEY].reset_index(drop=True).merge(
            units[UNIT_KEY + ["target"]], on=UNIT_KEY, how="left", validate="one_to_one")
        if keyed["target"].isna().any():
            raise ValueError(f"{int(keyed['target'].isna().sum())} row(s) of the table have no unit with a target")
        targets = keyed["target"].astype("string")
        rows = []
        for label, flags in self.absent.items():
            for target in sorted(targets.dropna().unique()):
                mask = (targets == target).to_numpy(dtype=bool)
                rows.append({"source": label, "target": str(target), "n_units": int(mask.sum()),
                             "n_missing": int((mask & flags).sum())})
        return pd.DataFrame(rows, columns=["source", "target", "n_units", "n_missing"]).astype(
            {"source": "string", "target": "string", "n_units": "int64", "n_missing": "int64"})

    def missing_counts(self) -> pd.DataFrame:
        """The missing report of a task without classes (a value target): per label in order, the units and
        those missing, over every unit the table holds.

        Returns
        -------
        pandas.DataFrame
            ``source``, ``n_units``, ``n_missing``: :meth:`missing_by_class`'s
            counts with no class to split them by.
        """
        n = int(len(self.frame))
        rows = [{"source": label, "n_units": n, "n_missing": int(np.asarray(flags, dtype=bool).sum())}
                for label, flags in self.absent.items()]
        return pd.DataFrame(rows, columns=["source", "n_units", "n_missing"]).astype(
            {"source": "string", "n_units": "int64", "n_missing": "int64"})

    def select(self, columns: t.Sequence[str]) -> "TableInputs":
        """The same table restricted to ``columns`` (no copy of the frame)."""
        unknown = [c for c in columns if c not in self.columns]
        if unknown:
            raise ValueError(f"column(s) {unknown} were not assembled")
        return dataclasses.replace(self, columns=list(columns))

    def select_sources(self, sources: t.Sequence[str]) -> "TableInputs":
        """The table restricted to ``sources``' columns, keeping only their required-row flags."""
        columns = [c for s in sources for c in self.source_columns[s]]
        return dataclasses.replace(self.select(columns),
                                   required={s: v for s, v in self.required.items() if s in sources})

    def join(self, other: "TableInputs") -> "TableInputs":
        """This table's columns beside ``other``'s, both assembled over the same units in the same order.

        How a rung adds a block assembled on its own (a permuted covariate set,
        ``models.experiment.permute_persons``) to the experiment's shared table.

        Raises
        ------
        ValueError
            Different units, or a column or source given by both.
        """
        if not self.frame[UNIT_KEY].reset_index(drop=True).equals(other.frame[UNIT_KEY].reset_index(drop=True)):
            raise ValueError("the two tables were assembled over different units")
        clash = sorted((set(self.columns) & set(other.columns)) | (set(self.source_columns) & set(other.source_columns)))
        if clash:
            raise ValueError(f"column(s) or source(s) {clash} are given by both tables")
        frame = pd.concat([self.frame[UNIT_KEY + self.columns].reset_index(drop=True),
                           other.frame[other.columns].reset_index(drop=True)], axis=1)
        return TableInputs(frame=frame, columns=[*self.columns, *other.columns],
                           absent={**self.absent, **other.absent},
                           provenance=[*self.provenance, *other.provenance],
                           source_columns={**self.source_columns, **other.source_columns},
                           required={**self.required, **other.required})

    def take(self, units: pd.DataFrame, columns: t.Sequence[str] | None = None) -> pd.DataFrame:
        """The input rows of ``units``, in their order: a float frame of ``columns`` (all by default).

        Raises
        ------
        ValueError
            A unit this table was not assembled for.
        """
        cols = list(self.columns if columns is None else columns)
        return _rows_of(units, self.frame[UNIT_KEY + cols])[cols].astype("float64")


def _rows_of(units: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """``table``'s row of each of ``units``, in their order; a unit ``table`` has no row for is refused."""
    keyed = units[UNIT_KEY].reset_index(drop=True).merge(table, on=UNIT_KEY, how="left", validate="many_to_one",
                                                         indicator=True)
    stray = int((keyed["_merge"] != "both").sum())
    if stray:
        raise ValueError(f"{stray} unit(s) are not in the assembled table; assemble over every unit first")
    return keyed


# --- pricing ---------------------------------------------------------------------


def _directory_bytes(directory: paths.StorePath, filesystem) -> int | None:
    if not paths.exists(directory, filesystem):
        return None
    return int(tree.file_sizes(directory, filesystem=filesystem)["n_bytes"].sum())


def _embeddings_dir(root, run_id: str) -> paths.StorePath:
    from riseup.models.io import runs

    return paths.join(runs.run_dir(root, run_id), runs.EMBEDDINGS_DIRNAME)


def embedding_run_of(source: Source, embedding_runs: t.Mapping[str, str] | None) -> str:
    """The embedding run an ``embeddings`` source reads: its set's run, or the run id it names (pinned).

    ``embedding_runs`` maps each embedding set of the experiment spec to its
    run id (``models.experiment.embedding_plans``); a set name never has the
    form of a run id (refused at load), so the two cannot be confused.

    Raises
    ------
    ValueError
        A set name ``embedding_runs`` does not resolve.
    """
    if embedding_runs and source.name in embedding_runs:
        return str(embedding_runs[source.name])
    if models_schema.RUN_ID_PATTERN.fullmatch(source.name):
        return source.name
    raise ValueError(f"embeddings source {source.text!r} names set {source.name!r}, which embedding_runs does not "
                     "resolve to a run (models.experiment.embedding_plans resolves the experiment spec's "
                     "embedding_sets)")


def price_sources(
    root: paths.StorePath, sources: t.Sequence[Source], *, filesystem=None, epoch_length_s: int | None = None,
    embedding_runs: t.Mapping[str, str] | None = None,
) -> dict[str, int | None]:
    """The bytes each source would read, from listings only: ``{source text: bytes or None}``.

    An upper bound for a feature store (every shard, though only the units'
    participants' shards are opened). ``None`` is a source that could not be
    priced (its store is absent), which a budget check refuses. Every
    ``covariates`` source shares one read of the root's table, priced once
    under :data:`COVARIATES_PRICE_KEY` (the table and its dictionary; an upper
    bound, since only the sets' names are read), and every ``nights`` source one
    read of the intervals table, under :data:`NIGHTS_PRICE_KEY` (an upper bound:
    only the units' participants and the named columns are read). ``epoch_length_s`` (the
    unit's resolution) prices the ``calendar`` source's coverage table at that
    resolution only; ``None`` prices every resolution, an upper bound. An
    ``embeddings`` source is priced by listing its run's table
    (:func:`embedding_run_of` over ``embedding_runs``): ``None`` while the run
    is absent.
    """
    out: dict[str, int | None] = {}
    for source in sources:
        if source.kind in ("features", "window_qc"):
            table = "windowed_features" if source.kind == "features" else "window_qc"
            directory = features.feature_table_dir(root, source.name, table)
            out[source.text] = _directory_bytes(directory, filesystem)
        elif source.kind == "demographics":
            try:
                out[source.text] = paths.size(
                    participants_table.find_participants_file(root, filesystem=filesystem), filesystem)
            except (FileNotFoundError, ValueError):
                out[source.text] = None
        elif source.kind == "calendar":
            out[source.text] = budget.table_bytes(root, table="coverage", filesystem=filesystem,
                                                  epoch_length_s=epoch_length_s)
        elif source.kind == "embeddings":
            out[source.text] = _directory_bytes(_embeddings_dir(root, embedding_run_of(source, embedding_runs)),
                                                filesystem)
        elif source.kind == "covariates":
            from riseup.preprocessing.tables import covariates as covariates_table

            out[COVARIATES_PRICE_KEY] = covariates_table.covariates_bytes(root, filesystem=filesystem)
        elif source.kind == "nights":
            out[NIGHTS_PRICE_KEY] = budget.table_bytes(root, table="intervals", filesystem=filesystem)
        else:
            raise ValueError(f"source {source.text!r}: no price is defined for the kind {source.kind!r}")
    return out


# --- the store check ----------------------------------------------------------------


def store_unusable_signal(root: paths.StorePath, config: t.Mapping[str, t.Any], *, filesystem=None) -> str | None:
    """The root's reason when a feature store summarises a signal the root declares unusable, else ``None``.

    ``config`` is the store's ``config.json``; the declaration is the root's
    (``canonical.dataset_unusable_columns``, its ``epochs`` columns). A model
    refuses such a store (:func:`check_store`), and the pages that offer feature
    sets mark it (``experiments.compose.refused_feature_sets``) by this one
    reading.
    """
    unusable = canonical.dataset_unusable_columns(root, filesystem=filesystem).get("epochs", {})
    signal = config.get("signal_column")
    return unusable[signal] if signal in unusable else None


def store_from_other_build(root: paths.StorePath, config: t.Mapping[str, t.Any], *,
                           filesystem=None) -> tuple[str, runs.BuildRead] | None:
    """``(the build a feature store was swept from, the root's build)`` when they differ, else ``None``.

    ``config`` is the store's ``config.json``. Both builds are read finished or
    not: the store's from ``features.build_read``, the root's as its last
    recorded build (``runs.read_build``), so a set swept from an earlier build is
    caught while a later build has not recorded itself as finished, as the
    sweep's resume catches it. The two differ only when both are known
    (``canonical.is_other_build``): unknown, a store or a root with no build
    recorded, is never out of date. A model refuses such a store
    (:func:`check_store`), since its features may not describe the tables the
    units come from, and the pages that offer feature sets mark it
    (``experiments.compose.refused_feature_sets``) by this one reading.
    """
    swept_from = features.build_read(config)
    build = runs.read_build(root, filesystem=filesystem)
    return (swept_from, build) if canonical.is_other_build(swept_from, build.current) else None


def check_store(
    root: paths.StorePath, slug: str, unit: t.Any, *, split: str | None = None,
    assignment_hash: str | None = None, filesystem=None,
) -> dict[str, t.Any]:
    """The feature store's configuration, refused unless it holds the task's units.

    Parameters
    ----------
    root, slug
        The store, ``<root>/features/<slug>/``.
    unit : tasks.spec.UnitSpec
        The task spec's unit.
    split, assignment_hash : str, optional
        The task's frozen split and its membership fingerprint. A store swept
        over one set of **that** split (``config.json``'s ``population``) must
        carry the same fingerprint: one swept over another freeze of it holds
        other people's windows under the same names.

    Returns
    -------
    dict
        The store's ``config.json``, less :data:`features.UNHASHED_CONFIG_KEYS`:
        a learner's id hashes what is returned here.

    Raises
    ------
    ValueError
        No such store, an incomplete one, one swept from another build of the
        canonical tables than the root's (``canonical.is_other_build``: either
        build unknown is accepted; :func:`store_from_other_build`), a grid other
        than the unit's -- naming what the store holds -- or a store of a signal
        the root declares unusable (:func:`store_unusable_signal`).
    """
    from riseup.models.tasks import units as task_units

    config = features.read_config(root, slug, filesystem=filesystem)
    if config is not None:
        # The consumer's gate: a store swept over a signal the root declares unusable is not read
        # (the sweep itself does not check, and still sweeps it).
        reason = store_unusable_signal(root, config, filesystem=filesystem)
        if reason is not None:
            signal = config.get("signal_column")
            raise ValueError(f"the feature store {slug!r} summarises the signal {signal!r}, and "
                             + canonical.unusable_message(root, "epochs", signal, reason))
    if config is None:
        held = []
        directory = canonical.features_dir(paths.location(root, filesystem))
        if paths.is_dir(directory, filesystem):
            held = sorted(name for name, is_file in paths.list_dir(directory, filesystem) if not is_file)
        raise ValueError(f"no feature store {slug!r} under features/; it holds {held}")
    if not features.is_feature_store_complete(root, slug, filesystem=filesystem):
        raise ValueError(f"the feature store {slug!r} is not complete: finish its sweep (python -m riseup.run.windowing)")
    builds = store_from_other_build(root, config, filesystem=filesystem)
    if builds is not None:
        swept_from, build = builds
        raise ValueError(
            f"the feature store {slug!r} was swept from build {swept_from} of the canonical tables, and "
            f"{build.since()}, so its features may not describe the tables the units come from. Sweep it again "
            "from the current tables "
            "(python -m riseup.run.windowing, with its settings and --overwrite)")
    wanted = {
        "epoch_length_s": unit.epoch_length_s,
        "length": unit.length,
        "step_size": unit.step_size,
        "max_gap_days": unit.max_gap_days,
        "respect_sessions": task_units.RESPECT_SESSIONS,
    }
    wrong = {k: (config.get(k), v) for k, v in wanted.items() if config.get(k) != v}
    population = config.get("population") or {}
    if (assignment_hash is not None and population.get("split") == split
            and population.get("assignment_hash") not in (None, assignment_hash)):
        wrong["population"] = (f"{population.get('split')} {population.get('assignment_hash')}",
                               f"{split} {assignment_hash}")
    if wrong:
        detail = "; ".join(f"{k}: the store holds {held!r}, the task's unit {want!r}" for k, (held, want) in wrong.items())
        raise ValueError(
            f"the feature store {slug!r} was swept on another grid than the task's units ({detail}). "
            "Sweep a store at the unit's settings, or change the task spec's unit")
    return {key: value for key, value in config.items() if key not in features.UNHASHED_CONFIG_KEYS}


# --- the sources ------------------------------------------------------------------


def _join(units: pd.DataFrame, table: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """``table``'s ``columns`` on ``units``' rows (by key), and which units had a row."""
    keyed = units[UNIT_KEY].reset_index(drop=True).merge(
        table[UNIT_KEY + columns].assign(_present=True), on=UNIT_KEY, how="left", validate="many_to_one")
    present = keyed["_present"].notna().to_numpy(dtype=bool)
    return keyed[columns], present


def _store_source(root, source: Source, units, unit, *, split, assignment_hash,
                  filesystem) -> tuple[pd.DataFrame, np.ndarray, dict]:
    config = check_store(root, source.name, unit, split=split, assignment_hash=assignment_hash, filesystem=filesystem)
    signal = config["signal_column"]
    ids = sorted(units[schema.PARTICIPANT_ID_COLUMN].astype(str).unique())
    if source.kind == "features":
        picked = source.feature_columns
        gated = [c for c in picked if FEATURE_FAMILY_OF[c] in CIRCADIAN_FAMILIES]
        tables = features.read_feature_tables(
            root, source.name, tables=["windowed_features"] + (["window_qc"] if gated else []),
            participant_ids=ids, filesystem=filesystem,
        )
        table = tables["windowed_features"]
        names = [f"{signal}__{c}" for c in picked]
        if gated:
            # Each circadian column is gated by its own store's qc_pass, named with its
            # family or on its own: "the circadian columns on this row are usable" (rhythmometry.md).
            verdict = tables["window_qc"][UNIT_KEY + ["qc_pass"]]
            table = table.merge(verdict, on=UNIT_KEY, how="left", validate="one_to_one")
            unusable = ~table["qc_pass"].fillna(False).astype(bool).to_numpy()
            for column in gated:
                table[column] = table[column].astype("Float64").mask(unusable)
    else:
        table = features.read_feature_tables(
            root, source.name, tables=["window_qc"], participant_ids=ids, filesystem=filesystem,
        )["window_qc"]
        picked = list(WINDOW_QC_FEATURES)
        names = [f"{signal}__qc__{c}" for c in picked]
    table = table[UNIT_KEY + picked].copy()
    table[schema.PARTICIPANT_ID_COLUMN] = table[schema.PARTICIPANT_ID_COLUMN].astype(schema.ID_DTYPE)
    for c in picked:
        table[c] = pd.to_numeric(table[c].astype("Float64"), errors="coerce").astype("float64")
    table = table.rename(columns=dict(zip(picked, names)))
    values, present = _join(units, table, names)
    return values, present, {"source": source.text, "config": config}


def demographics_lookup(people: pd.DataFrame, source: Source) -> list[str]:
    """The lookup rules a demographics source has on this participants file, in order (:data:`DEMOGRAPHICS_LOOKUP`).

    Raises
    ------
    ValueError
        A column the source names that the file does not have.
    """
    absent = [column for _, column in source.columns if column not in people.columns]
    if absent:
        raise ValueError(f"source {source.text!r}: the participants file has no column(s) {absent}; it has "
                         f"{sorted(c for c in people.columns if c != schema.PARTICIPANT_ID_COLUMN)}")
    available = {"session": schema.SESSION_COLUMN in people.columns,
                 "time": participants_table.TIMESTAMP_COLUMN in people.columns, "person": True}
    return [rule for rule in DEMOGRAPHICS_LOOKUP if available[rule]]


def demographics_reading_target(source: Source, target_columns: t.Iterable[str]) -> list[str]:
    """The participants columns a ``demographics[...]`` source names that its task's label file was built from.

    A rung reading the column its target was made from reads its own answer
    (``demographics[sex=sex]`` on a task whose classes are the ``sex``
    column's values), so the experiment refuses it at planning, naming the
    column. ``target_columns`` is what the label file's catalogue entry records
    (``outcomes.labels.built_from_columns``); a supplied label file recording
    none is not checked. Only the same column is caught: a column carrying the
    same fact under another name (a year of birth beside an ``age`` target) is
    the researcher's judgement. **Pure.**
    """
    target = set(target_columns)
    return [column for _, column in source.columns if column in target]


def demographics_version(people: pd.DataFrame, source: Source, dictionary: t.Mapping[str, t.Any] | None) -> str:
    """A ``demographics[...]`` source's content version: ``"sha256:<16 hex>"``. **Pure.**

    What a fit run hashes about the participants file it reads, so a changed
    value of a column the source names is a new run, as a changed covariates
    table is (``covariates.source_version``). ``participants.columns_fingerprint``
    over **every** row of the file's key (``schema.participants_key``: the
    lookup's ``participant_id``, ``session_id`` and ``timestamp``, and the label
    span, where the file has them) and the source's columns in role order, and
    the entries of those columns in ``participants.json`` that decide how a
    value is read: the ``Levels`` keys (sorted), ``Units`` and ``Format``; a
    description, which decides nothing, is not in it. A column without an
    entry, or a root without a dictionary, records all three as ``None``.
    Every row rather than the task's people only, so the version is the file's
    and not the units'.

    Raises
    ------
    ValueError
        A column the file does not have.
    """
    named = list(dict.fromkeys(column for _, column in source.columns))
    columns = list(dict.fromkeys([*schema.participants_key(people), *named]))
    extra = {}
    for column in named:
        entry = (dictionary or {}).get(column)
        entry = entry if isinstance(entry, dict) else {}
        extra[column] = {"Levels": sorted(str(k) for k in (entry.get("Levels") or {})) or None,
                         "Units": entry.get("Units"), "Format": entry.get("Format")}
    return participants_table.columns_fingerprint(people, columns, extra)


#: How many units each lookup rule resolved, per named column, as recorded beside
#: the experiment (never hashed); the counts partition the units.
#: ``time_after_start`` counts units whose every dated row is later than their
#: start, so they read the earliest. ``session_empty_person`` and
#: ``session_empty_missing`` count units that reached the person rule although
#: the file has a row for their own session, holding no value for the column:
#: the person's one value was taken, or the person has several and the unit is
#: left missing rather than refused.
DEMOGRAPHICS_LOOKUP_COUNTS: tuple[str, ...] = ("session", "time", "time_after_start", "session_empty_person",
                                               "session_empty_missing", "person", "missing")


def _lookup_values(people: pd.DataFrame, units: pd.DataFrame, column: str, rules: list[str],
                   source: Source) -> tuple[pd.Series, dict[str, int]]:
    """One participants column's value for each unit (index reset), by the rules in order (module docstring).

    Returns the values and how many units each rule resolved
    (:data:`DEMOGRAPHICS_LOOKUP_COUNTS`).
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    stamp = participants_table.TIMESTAMP_COLUMN
    n = len(units)
    out = pd.Series([pd.NA] * n, dtype=object)
    counts = dict.fromkeys(DEMOGRAPHICS_LOOKUP_COUNTS, 0)
    done = np.zeros(n, dtype=bool)
    rows = people.loc[people[column].notna()].copy()
    rows[pid] = rows[pid].astype("string")
    unit_pid = units[pid].astype("string").reset_index(drop=True)
    if rows.empty or n == 0:
        counts["missing"] = n
        return out, counts

    if "session" in rules and schema.SESSION_COLUMN in units.columns:
        kept = [pid, schema.SESSION_COLUMN, column] + ([stamp] if "time" in rules else [])
        session = rows[kept].astype({schema.SESSION_COLUMN: "string"})
        session = session.loc[session[schema.SESSION_COLUMN].notna()]
        if "time" in rules:
            # Several rows of one session: the last by timestamp is the session's value.
            session = session.assign(**{stamp: pd.to_datetime(session[stamp])}).sort_values(
                stamp, kind="stable", na_position="first")
            one = session.drop_duplicates([pid, schema.SESSION_COLUMN], keep="last")
        else:
            distinct = session.groupby([pid, schema.SESSION_COLUMN], observed=True)[column].nunique()
            several = distinct.loc[distinct > 1]
            if len(several):
                people_torn = several.index.get_level_values(0).nunique()
                raise ValueError(
                    f"source {source.text!r}: the participants column {column!r} gives several distinct values "
                    f"to one session for {people_torn:,} participant(s), and no timestamp says "
                    "which a unit reads")
            one = session.drop_duplicates([pid, schema.SESSION_COLUMN])
        one = one.set_index([pid, schema.SESSION_COLUMN])[column]
        keyed = pd.MultiIndex.from_arrays([unit_pid, units[schema.SESSION_COLUMN].astype("string").reset_index(drop=True)])
        found = pd.Series(one.reindex(keyed).to_numpy(dtype=object))
        hit = found.notna().to_numpy(dtype=bool) & ~done
        out[hit] = found[hit]
        done |= hit
        counts["session"] = int(hit.sum())

    if "time" in rules and not done.all():
        timed = rows.loc[rows[stamp].notna(), [pid, stamp, column]].copy()
        timed[stamp] = pd.to_datetime(timed[stamp]).astype("datetime64[ns]")
        if not timed.empty:
            left = pd.DataFrame({pid: unit_pid, "_at": pd.to_datetime(units["window_start"]).astype(
                "datetime64[ns]").reset_index(drop=True), "_row": np.arange(n)})
            left = left.loc[~done & left[pid].isin(set(timed[pid])).to_numpy(dtype=bool)]
            if not left.empty:
                before = pd.merge_asof(left.sort_values("_at"), timed.sort_values(stamp), left_on="_at",
                                       right_on=stamp, by=pid, direction="backward")
                earliest = timed.sort_values(stamp, kind="stable").drop_duplicates(pid).set_index(pid)[column]
                dated_before = before[column].notna().to_numpy(dtype=bool)
                value = before[column].where(dated_before, before[pid].map(earliest))
                out[before["_row"].to_numpy()] = value.to_numpy(dtype=object)
                done[before["_row"].to_numpy()] = True
                counts["time"] = int(dated_before.sum())
                counts["time_after_start"] = int((~dated_before).sum())

    if "person" in rules and not done.all():
        distinct = rows.groupby(pid, observed=True)[column].nunique()
        several = set(distinct.index[distinct > 1])
        single = rows.drop_duplicates(pid).set_index(pid)[column].loc[lambda v: ~v.index.isin(list(several))]
        pending = ~done
        # A unit whose own session has a row holding no value for the column is not
        # refused: it reads the person's one value, or is missing when there are several.
        own = np.zeros(n, dtype=bool)
        if "session" in rules and schema.SESSION_COLUMN in units.columns:
            sessions = people[[pid, schema.SESSION_COLUMN]].astype("string").dropna().drop_duplicates()
            keys = pd.MultiIndex.from_frame(sessions)
            unit_session = units[schema.SESSION_COLUMN].astype("string").reset_index(drop=True)
            own = pd.MultiIndex.from_arrays([unit_pid, unit_session]).isin(keys) & pending
        found = unit_pid.map(single)
        known = found.notna().to_numpy(dtype=bool)
        torn_units = unit_pid.isin(several).to_numpy(dtype=bool)
        empty_person = own & known
        empty_missing = own & torn_units
        out[empty_person] = found[empty_person].to_numpy(dtype=object)
        counts["session_empty_person"] = int(empty_person.sum())
        counts["session_empty_missing"] = int(empty_missing.sum())
        done |= empty_person
        pending = pending & ~own
        torn = sorted(set(unit_pid[pending & torn_units]))
        if torn:
            raise ValueError(
                f"source {source.text!r}: the participants column {column!r} gives {len(torn):,} "
                f"participant(s) several distinct values, and nothing says which a unit reads: "
                f"{_torn_cause(rules, schema.SESSION_COLUMN in units.columns)}")
        hit = known & pending
        out[hit] = found[hit].to_numpy(dtype=object)
        done |= hit
        counts["person"] = int(hit.sum())
        counts["missing"] = int((~done & ~empty_missing).sum())
        return out, counts
    counts["missing"] = int((~done).sum())
    return out, counts


def _torn_cause(rules: list[str], units_have_session: bool) -> str:
    """Why the person rule was reached for a person with several values, and what would resolve it."""
    if "session" in rules and units_have_session:
        why = ("these units' session_id has no row of theirs in the participants file (are the file's sessions "
               "the recordings' sessions?)")
    elif "session" in rules:
        why = "the units carry no session_id to match the file's"
    else:
        why = "the participants file has no session_id"
    if "time" in rules:
        why += ", and none of their rows holding a value has a timestamp"
    else:
        why += ", and no timestamp"
    return why + "; a row per recorded session_id, or a timestamp on each row, would resolve it"


def _year_of(values: pd.Series) -> pd.Series:
    """A ``birth_year`` column's values as years: a number as given, a date of birth by its year."""
    numeric = pd.to_numeric(values, errors="coerce").astype("float64")
    dated = values.notna() & numeric.isna()
    if dated.any():
        numeric[dated] = pd.to_datetime(values[dated], errors="coerce").dt.year.astype("float64")
    return numeric


def _check_role_kind(source: Source, role: str, read: participants_table.ParticipantColumn) -> None:
    """Refuse a column whose kind does not fit its role (:data:`DEMOGRAPHICS_KINDS`).

    The kind is the participants file's own (``participants.json`` and the
    file's type, ``tables/participants.column_kind``), so ``age`` described by
    ``Levels`` (bands) is refused here rather than read as a number and so as
    missing for every unit. A column holding no value at all is left to the
    refusal of a column with no value for any unit.
    """
    fits = DEMOGRAPHICS_KINDS[role]
    if read.kind in fits or not read.values.notna().any():
        return
    raise ValueError(
        f"source {source.text!r}: the participants column {read.name!r} ({role}) is a {read.kind} column (by its "
        f"participants.json entry and the file's type), and {role} reads a {' or '.join(fits)} column: "
        f"{_DEMOGRAPHICS_REMEDIES[role]}")


def _demographics(root, source: Source, units, *, filesystem) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    """One demographics source's columns for every unit, and its per-role missing flags (module docstring)."""
    people = participants_table.read_participants(root, filesystem=filesystem)
    rules = demographics_lookup(people, source)
    # A column failing its participants.json entry (a value outside its Levels or
    # range) is refused here, as by every consumer reading a column;
    # the values read are the file's own, so a conformant column reads as before.
    try:
        dictionary = participants_table.read_dictionary(root, filesystem=filesystem)
    except ValueError as error:
        raise ValueError(f"source {source.text!r}: {error}") from None
    for role, column in source.columns:
        try:
            read = participants_table.participant_column(people, column, dictionary=dictionary)
        except participants_table.ParticipantColumnError as error:
            raise ValueError(f"source {source.text!r}: {error}") from None
        _check_role_kind(source, role, read)
    pid = schema.PARTICIPANT_ID_COLUMN
    people = people.assign(**{pid: people[pid].astype(schema.ID_DTYPE)})
    units = units.reset_index(drop=True)
    columns = dict(source.columns)
    looked = {role: _lookup_values(people, units, column, rules, source) for role, column in columns.items()}
    values = {role: v for role, (v, _) in looked.items()}
    for role, column in columns.items():
        if len(units) and values[role].isna().all():
            raise ValueError(f"source {source.text!r}: the participants column {column!r} ({role}) holds no value "
                             "for any unit's participant")
    out = pd.DataFrame(index=units.index)
    if "birth_year" in columns:
        out["age"] = units["window_start"].dt.year.astype("float64") - _year_of(values["birth_year"])
    elif "age" in columns:
        out["age"] = pd.to_numeric(values["age"], errors="coerce").astype("float64")
    if "sex" in columns:
        sexes = values["sex"].astype("string")
        for value in sorted(sexes.dropna().unique()):
            out[f"sex__{_column_safe(str(value))}"] = (sexes == value).fillna(False).astype("float64")
    # Missing per role, by whether the unit read a value of its column: a person the file lacks reads none for any
    # role, and a unit with no sex has every indicator 0, which no value of the table shows.
    missing = {f"{source.text}[{role}]": values[role].isna().to_numpy(dtype=bool) for role in columns}
    # How many units each rule resolved: recorded beside the experiment, never hashed.
    return out, missing, {"source": source.text, "columns": list(out.columns), "lookup": rules,
                          "lookup_counts": {role: counts for role, (_, counts) in looked.items()}}


def circadian_not_applicable_message(source_text: str, families: t.Sequence[str], *, length: int | None = None,
                                      minimum: int | None = None) -> str:
    """Why a source's circadian families hold nothing, and the two remedies: the one wording."""
    why = (f"its store's windows are {length} day(s), below min_valid_days_per_window={minimum}, so every "
           "window reports CIRCADIAN_NOT_APPLICABLE" if length is not None else
           "no window of its store passed the circadian QC (qc_pass) for these units")
    return (f"source {source_text!r} reads the circadian famil(ies) {sorted(families)}, and {why}: those columns "
            "would be empty. Sweep a store whose window length is at least min_valid_days_per_window "
            "(python -m riseup.run.windowing --data-root <root> --window-length ...), or drop the famil(ies) from the source "
            "(features:<store>[descriptive])")


def _refuse_empty_columns(frame: pd.DataFrame, sources: t.Sequence[Source],
                          source_columns: t.Mapping[str, t.Sequence[str]]) -> None:
    """Refuse a column with no value for any unit, naming it and its source.

    A model handed an all-missing column fails inside its own code, if at all
    (a histogram gradient-boosting fit fails in its binning with a numpy
    message), and a column nobody has carries no information. A circadian
    column empty because its store passed no window says how to fix that.
    """
    for source in sources:
        empty = [c for c in source_columns.get(source.text, ()) if frame[c].isna().all()]
        if not empty:
            continue
        # A features column is <signal>__<feature>: its family is its feature's.
        circadian = sorted({FEATURE_FAMILY_OF[c.rsplit("__", 1)[-1]] for c in empty
                            if FEATURE_FAMILY_OF.get(c.rsplit("__", 1)[-1]) in CIRCADIAN_FAMILIES}
                           ) if source.kind == "features" else []
        if circadian:
            raise ValueError(circadian_not_applicable_message(source.text, circadian))
        raise ValueError(f"source {source.text!r} gives column(s) {empty} with no value for any unit: a column "
                         "nobody has carries nothing a model can read. Drop the source, or check what it "
                         "reads (a store, a participants column, a covariate this cohort does not record)")


def _column_safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_") or "value"


def first_days(coverage: pd.DataFrame) -> pd.Series:
    """Each participant's first recorded day: the earliest ``date`` of the coverage table.

    Returns
    -------
    pandas.Series
        Indexed by ``participant_id`` (str), midnight timestamps.
    """
    first = coverage.groupby(coverage[schema.PARTICIPANT_ID_COLUMN].astype(str), observed=True)["date"].min()
    return pd.to_datetime(first).rename("first_day")


def calendar_inputs(units: pd.DataFrame, first_days: pd.Series) -> pd.DataFrame:
    """The ``calendar`` source's columns for each unit: the one definition of the calendar inputs.

    The calendar-only rung reads them through :func:`assemble`, and the
    experiment's balance report (``riseup.analysis.balance``) describes the same
    columns on the units each reading scores, so the two cannot drift apart.
    Pure: the first days come in as data (:func:`first_days`).

    Parameters
    ----------
    units : pandas.DataFrame
        Any table with ``participant_id`` and ``window_start``; a unit may
        appear more than once (a matched table lists a reused control once per
        set).
    first_days : pandas.Series
        Each participant's first recorded day, indexed by ``participant_id``.

    Returns
    -------
    pandas.DataFrame
        :data:`CALENDAR_COLUMNS` as float64, one row per row of ``units`` in
        its order (index reset). A participant without a first day has a NaN
        ``days_since_first_day``.
    """
    first = first_days.copy()
    first.index = first.index.astype(str)
    start = units["window_start"].reset_index(drop=True)
    first_day = units[schema.PARTICIPANT_ID_COLUMN].astype(str).reset_index(drop=True).map(first)
    angle = 2.0 * np.pi * (start.dt.month.astype("float64") - 1.0) / 12.0
    out = pd.DataFrame({
        "month_sin": np.sin(angle),
        "month_cos": np.cos(angle),
        "year": start.dt.year.astype("float64"),
        "days_since_first_day": (start - pd.to_datetime(first_day)).dt.days.astype("float64"),
    })
    return out[list(CALENDAR_COLUMNS)]


def _calendar(root, units, *, coverage_reader, filesystem) -> tuple[pd.DataFrame, np.ndarray, dict]:
    ids = sorted(units[schema.PARTICIPANT_ID_COLUMN].astype(str).unique())
    first = first_days(coverage_reader(ids))
    out = calendar_inputs(units, first)
    present = units[schema.PARTICIPANT_ID_COLUMN].astype(str).isin(first.index).to_numpy(dtype=bool)
    return out, present, {"source": "calendar"}


def _embeddings(root, source: Source, units, *, run_id: str, filesystem) -> tuple[pd.DataFrame, np.ndarray, dict]:
    from riseup.models.io import runs

    ids = sorted(units[schema.PARTICIPANT_ID_COLUMN].astype(str).unique())
    try:
        table = runs.read_embeddings(root, run_id, participants=ids, filesystem=filesystem)
    except FileNotFoundError as error:
        raise ValueError(f"source {source.text!r}: no embedding run {run_id!r} ({error}); compute it with "
                         "python -m riseup.run.embed first") from error
    table = table.copy()
    table[schema.PARTICIPANT_ID_COLUMN] = table[schema.PARTICIPANT_ID_COLUMN].astype(schema.ID_DTYPE)
    for c in ("window_start", "window_end"):
        table[c] = pd.to_datetime(table[c]).astype("datetime64[ns]")
    names = [c for c in table.columns if c not in UNIT_KEY]
    if not names:
        raise ValueError(f"source {source.text!r}: the embeddings table holds no embedding column")
    for c in names:
        table[c] = table[c].astype("float64")
    values, present = _join(units, table, names)
    return values, present, {"source": source.text, "run_id": run_id, "n_columns": len(names)}


def covariate_columns(inputs: t.Mapping[str, t.Any], dictionary: t.Mapping[str, t.Mapping]) -> list[str]:
    """The columns a covariate set gives, in its order: ``covariate__<name>``, and ``…__missing`` after a measurement."""
    from riseup.preprocessing.tables import covariates as covariates_table

    out = []
    for name in inputs:
        out.append(f"{COVARIATE_PREFIX}{name}")
        if dictionary[name]["kind"] == "measurement":
            out.append(f"{COVARIATE_PREFIX}{name}{covariates_table.MISSING_SUFFIX}")
    return out


def _covariates(source: Source, units, *, inputs: t.Mapping[str, t.Any], table: pd.DataFrame,
                dictionary: t.Mapping) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    """One set's columns for every unit, read strictly before its first day, and its per-measurement missing flags."""
    from riseup.preprocessing.tables import covariates as covariates_table

    units = units.reset_index(drop=True)
    at = pd.DataFrame({
        "participant_id": units[schema.PARTICIPANT_ID_COLUMN].astype("string"),
        "date": pd.to_datetime(units["window_start"]).dt.normalize().astype("datetime64[ns]"),
    })
    values = covariates_table.as_of(table, dictionary, at, inputs=dict(inputs)).reset_index(drop=True)
    values = values.rename(columns={c: f"{COVARIATE_PREFIX}{c}" for c in values.columns}).astype("float64")
    expected = covariate_columns(inputs, dictionary)
    if list(values.columns) != expected:
        raise ValueError(f"source {source.text!r}: the covariates read gave columns {list(values.columns)}, "
                         f"expected {expected}")
    missing = {}
    for name in inputs:
        if dictionary[name]["kind"] != "measurement":
            continue  # an event or a count is never missing: absence reads as 0
        flag = values[f"{COVARIATE_PREFIX}{name}{covariates_table.MISSING_SUFFIX}"].to_numpy() > 0
        missing[f"{source.text}[{name}]"] = flag
    record = {"source": source.text, "inputs": [[n, limit] for n, limit in inputs.items()]}
    return values, missing, record


def read_covariates_for(
    root: paths.StorePath, covariate_sets: t.Mapping[str, t.Mapping[str, t.Any]], *, filesystem=None,
    byte_budget: int | None = None, force_full_read: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """The root's covariates table, only the names the sets use, and its dictionary: one priced read.

    Raises
    ------
    ValueError
        No covariates table or dictionary at the root, or the read over the byte budget.
    """
    from riseup.preprocessing.tables import covariates as covariates_table

    names = sorted({name for inputs in covariate_sets.values() for name in inputs})
    try:
        return covariates_table.read_covariates(root, filesystem=filesystem, byte_budget=byte_budget,
                                                force_full_read=force_full_read, names=names)
    except FileNotFoundError as error:
        raise ValueError(
            f"a covariates source reads the root's supplied covariates table and its dictionary "
            f"({covariates_table.COVARIATES_STEM}.{{parquet,csv,tsv}} and {covariates_table.DICTIONARY_FILENAME}), "
            f"and this root has none ({error})") from error


def night_columns(night_set: t.Mapping[str, t.Any]) -> list[str]:
    """A night set's columns, in order: ``night__<column>__<statistic>`` for each column, then each statistic.

    ``night_set`` is a set's record (``models.experiment.NightSet.record``):
    ``columns``, ``statistics``, ``min_nights``.
    """
    return [f"{NIGHT_PREFIX}{c}__{s}" for c in night_set["columns"] for s in night_set["statistics"]]


def check_intervals(root: paths.StorePath, *, filesystem=None) -> None:
    """Refuse a root whose canonical intervals table is not complete: the one wording, wherever a night set reads.

    Raises
    ------
    ValueError
        The table absent, partial or stale (``canonical.canonical_table_state``), named, with the remedy.
    """
    state = canonical.canonical_table_state(root, "intervals", filesystem=filesystem)
    if state != canonical.STATE_COMPLETE:
        raise ValueError(
            f"a night set reads the root's canonical intervals table (one row per night), and this root's is "
            f"{state}: build the store's intervals with the cohort's runner, or drop the nights source")


def read_intervals_for(
    root: paths.StorePath, night_sets: t.Mapping[str, t.Mapping[str, t.Any]], *, participant_ids: t.Iterable[str],
    filesystem=None, byte_budget: int | None = None, force_full_read: bool = False,
) -> pd.DataFrame:
    """The root's intervals table for ``participant_ids``, only the columns the sets read: one priced read.

    The columns are ``nights.READ_COLUMNS`` and every column a set names, so a
    cohort-scale night table moves only what the summaries use.

    Raises
    ------
    ValueError
        No complete intervals table at the root (its state named, with the
        remedy), or the read over the byte budget.
    """
    from riseup.preprocessing.windowing import nights

    check_intervals(root, filesystem=filesystem)
    named = list(dict.fromkeys(c for body in night_sets.values() for c in body["columns"]))
    priced = budget.table_bytes(root, table="intervals", filesystem=filesystem)
    message = budget.refusal(priced, force=force_full_read, budget=byte_budget,
                             hint="name fewer night columns, or read fewer participants",
                             force_flag="force_full_read=True", budget_flag="byte_budget", root=root)
    if message is not None:
        raise budget.OverBudget(message)
    columns = [c for c in nights.READ_COLUMNS if c != schema.PARTICIPANT_ID_COLUMN] + named
    return canonical.read_canonical_tables(root, tables=["intervals"], participant_ids=sorted(set(participant_ids)),
                                           columns=columns, filesystem=filesystem, progress=False)["intervals"]


def _nights(source: Source, units, *, night_set: t.Mapping[str, t.Any],
            intervals: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    """One night set's columns for every unit, and its per-column missing flags (module docstring)."""
    from riseup.preprocessing.windowing import nights

    units = units.reset_index(drop=True)
    columns, statistics = list(night_set["columns"]), list(night_set["statistics"])
    min_nights = night_set["min_nights"]
    # n is always computed: availability is measured on it, whether or not the set names it.
    wanted = statistics if "n" in statistics else [*statistics, "n"]
    summary = nights.summarise(intervals, units[list(nights.WINDOW_COLUMNS)], columns=columns,
                               statistics=wanted, min_nights=min_nights)
    out = pd.DataFrame(index=units.index)
    missing: dict[str, np.ndarray] = {}
    flagged = [s for s in statistics if s != "n"]
    for column in columns:
        if len(units) and (summary[f"{column}__n"] == 0).all():
            raise ValueError(
                f"source {source.text!r}: the night column {column!r} is not available on this root: no usable night "
                "of these units carries it (a night counts when it is the unit's, passes night_qc_pass and holds a "
                "value). Drop it from the night set")
        for statistic in statistics:
            values = summary[f"{column}__{statistic}"]
            if statistic != "n" and len(units) and values.isna().all():
                raise ValueError(
                    f"source {source.text!r}: {column} {statistic} has no value for any unit: no unit holds "
                    f"min_nights={min_nights} usable nights of it" + (" (and an sd needs two)" if statistic == "sd"
                                                                     else "")
                    + ". Lower the set's min_nights (--set night_sets.<set>.min_nights=...), or drop the statistic")
            out[f"{NIGHT_PREFIX}{column}__{statistic}"] = values.to_numpy(dtype="float64")
        if flagged:
            # Missing per column, by its first statistic other than n (n is never missing).
            missing[f"{source.text}[{column}]"] = summary[f"{column}__{flagged[0]}"].isna().to_numpy(dtype=bool)
    return out, missing, {"source": source.text, "set": dict(night_set)}


def assemble(
    units: pd.DataFrame,
    sources: t.Sequence[str | Source],
    root: paths.StorePath,
    *,
    unit: t.Any,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
    coverage_reader: t.Callable[[list[str]], pd.DataFrame] | None = None,
    split: str | None = None,
    assignment_hash: str | None = None,
    covariate_sets: t.Mapping[str, t.Mapping[str, t.Any]] | None = None,
    covariates: tuple[pd.DataFrame, t.Mapping] | None = None,
    night_sets: t.Mapping[str, t.Mapping[str, t.Any]] | None = None,
    intervals: pd.DataFrame | None = None,
    embedding_runs: t.Mapping[str, str] | None = None,
) -> TableInputs:
    """One row of input columns per unit, from ``sources`` (module docstring).

    Parameters
    ----------
    units : pandas.DataFrame
        A units table's observation columns (``tasks.units.OBSERVATION_COLUMNS``),
        unique on :data:`UNIT_KEY`. A target column is refused (module docstring).
    sources : sequence of str or Source
        Possibly empty (the random-scores floor reads no column).
    root : Path or str
        The dataset root.
    unit : tasks.spec.UnitSpec
        The task's unit, which a feature store's grid must equal.
    filesystem, byte_budget, force_full_read
        As for every priced read.
    coverage_reader : callable, optional
        ``ids -> coverage table`` for the ``calendar`` source; by default the
        root's coverage table at the unit's resolution (``tasks.support.read_coverage``).
    split, assignment_hash : str, optional
        The task's split and its fingerprint, checked against a store swept
        over one of its sets (:func:`check_store`).
    covariate_sets : mapping, optional
        Set name -> its inputs (``{covariate: max_age_days}``, in order), for
        the ``covariates`` sources: the experiment spec's ``covariate_sets``.
    covariates : (table, dictionary), optional
        The covariates already read (the experiment reads them once, at
        planning); read here, priced, when not given.
    night_sets : mapping, optional
        Set name -> its record (``models.experiment.NightSet.record``:
        ``columns``, ``statistics``, ``min_nights``), for the ``nights`` sources:
        the experiment spec's ``night_sets``, or a kept model's.
    intervals : pandas.DataFrame, optional
        The intervals already read (:func:`read_intervals_for`; the experiment
        reads them once, at planning); read here, priced, when not given.
    embedding_runs : mapping, optional
        Embedding set -> its run id, for the ``embeddings:<set>`` sources
        (``models.experiment.embedding_plans``; :func:`embedding_run_of`). An
        ``embeddings:<run id>`` source needs none.

    Returns
    -------
    TableInputs

    Raises
    ------
    ValueError
        A target column among the units, a source refused (module docstring),
        two sources giving one column, or the read over the byte budget.
    """
    from riseup.models.tasks import units as task_units

    held = task_units.target_columns_in(units)
    if held:
        raise ValueError(f"the units carry target column(s) {held}; assemble over the observation columns "
                         "(tasks.units.OBSERVATION_COLUMNS): the table holds the predicted units too")
    parsed = [s if isinstance(s, Source) else parse_source(s) for s in sources]
    texts = [s.text for s in parsed]
    if len(set(texts)) != len(texts):
        raise ValueError(f"a source is named twice in {texts}")
    if units.duplicated(UNIT_KEY).any():
        raise ValueError("the units table repeats a unit; assemble over the unmatched units (one row per unit)")
    priced = price_sources(root, parsed, filesystem=filesystem, epoch_length_s=unit.epoch_length_s,
                           embedding_runs=embedding_runs)
    if parsed:
        # A source priced None is absent, refused by its own reader (naming what is missing); the priced
        # sources' bytes are then a lower bound of the read, refused above the budget all the same.
        unpriced = [k for k, v in priced.items() if v is None]
        message = budget.refusal(
            sum(v for v in priced.values() if v is not None), force=force_full_read, budget=byte_budget,
            hint="name fewer sources, or sweep a store over the task's participants only"
                 + (f" (could not price {unpriced}: is each store there?)" if unpriced else ""),
            force_flag="force_full_read=True", budget_flag="byte_budget", root=root,
        )
        if message is not None:
            raise budget.OverBudget(message)
    if coverage_reader is None:
        def coverage_reader(ids: list[str]) -> pd.DataFrame:
            from riseup.models.tasks import support

            return support.read_coverage(root, unit.epoch_length_s, participant_ids=ids, filesystem=filesystem,
                                         byte_budget=byte_budget, force_full_read=force_full_read)

    wanted_sets = {s.name for s in parsed if s.kind == "covariates"}
    if wanted_sets:
        absent = sorted(wanted_sets - set(covariate_sets or {}))
        if absent:
            raise ValueError(f"covariates source(s) for set(s) {absent}, which covariate_sets does not declare")
        if covariates is None:
            covariates = read_covariates_for(root, {n: covariate_sets[n] for n in wanted_sets},
                                             filesystem=filesystem, byte_budget=byte_budget,
                                             force_full_read=force_full_read)
    wanted_nights = sorted({s.name for s in parsed if s.kind == "nights"})
    if wanted_nights:
        absent = sorted(set(wanted_nights) - set(night_sets or {}))
        if absent:
            raise ValueError(f"nights source(s) for set(s) {absent}, which night_sets does not declare")
        if intervals is None:
            intervals = read_intervals_for(root, {n: night_sets[n] for n in wanted_nights},
                                           participant_ids=units[schema.PARTICIPANT_ID_COLUMN].astype(str),
                                           filesystem=filesystem, byte_budget=byte_budget,
                                           force_full_read=force_full_read)

    base = units[UNIT_KEY].reset_index(drop=True).copy()
    blocks: list[pd.DataFrame] = []
    missing: dict[str, np.ndarray] = {}
    provenance: list[dict[str, t.Any]] = []
    source_columns: dict[str, list[str]] = {}
    required: dict[str, np.ndarray] = {}
    for source in parsed:
        if source.kind in ("features", "window_qc"):
            values, present, record = _store_source(root, source, units, unit, split=split,
                                                    assignment_hash=assignment_hash, filesystem=filesystem)
        elif source.kind == "demographics":
            values, set_missing, record = _demographics(root, source, units, filesystem=filesystem)
            present = None
        elif source.kind == "calendar":
            values, present, record = _calendar(root, units, coverage_reader=coverage_reader, filesystem=filesystem)
        elif source.kind == "embeddings":
            values, present, record = _embeddings(root, source, units,
                                                  run_id=embedding_run_of(source, embedding_runs),
                                                  filesystem=filesystem)
        elif source.kind == "covariates":
            values, set_missing, record = _covariates(source, units, inputs=covariate_sets[source.name],
                                                      table=covariates[0], dictionary=covariates[1])
            present = None
        elif source.kind == "nights":
            values, set_missing, record = _nights(source, units, night_set=night_sets[source.name],
                                                  intervals=intervals)
            present = None
        else:
            raise ValueError(f"source {source.text!r}: the kind {source.kind!r} is not assembled here")
        clash = sorted(set(values.columns) & {c for b in blocks for c in b.columns})
        if clash:
            raise ValueError(f"source {source.text!r} gives column(s) {clash} another source already gives")
        blocks.append(values.reset_index(drop=True).astype("float64"))
        source_columns[source.text] = list(values.columns)
        if source.kind in REQUIRED_KINDS:
            required[source.text] = present
        if source.kind in ("demographics", "covariates", "nights"):
            # Per role, measurement or night column: one present flag per source means nothing here.
            missing.update(set_missing)
        else:
            missing[source.text] = ~np.asarray(present, dtype=bool)
        provenance.append(record)
    frame = pd.concat([base, *blocks], axis=1) if blocks else base
    columns = [c for b in blocks for c in b.columns]
    if len(frame):
        _refuse_empty_columns(frame, parsed, source_columns)
    return TableInputs(frame=frame, columns=columns, absent=missing, provenance=provenance,
                       source_columns=source_columns, required=required)


# --- pooling: one row per scoring key ----------------------------------------------------------------------

#: The poolings a clustering rung may name (its ``pool``, a learner-level choice hashed in the learner as
#: ``RunSpec.level = "key:<pool>"``): the mean of each column over a key's units, or the mean and the SD across them.
POOLS: tuple[str, ...] = ("mean", "mean_sd")

#: The suffix of a pooled SD's column (``<column>__pooled_sd``), so it is never read as a store's within-window ``sd``.
POOLED_SD_SUFFIX: str = "__pooled_sd"

#: The fewest units with a value a key's pooled SD is computed from; below it the SD is missing.
POOLED_SD_MIN_UNITS: int = 3

#: The columns a pooled key carries beside its scoring key: its span and how many units it pools.
_POOLED_SPAN: tuple[str, ...] = ("window_start", "window_end", "n_units")


@dataclasses.dataclass(frozen=True)
class Pooled:
    """One row per scoring key (:func:`pool`).

    Attributes
    ----------
    keys : pandas.DataFrame
        One row per key, in the order of each key's first unit among the units
        given: the scoring key's columns (``models.schema.scoring_key``), its
        span (``window_start`` its first unit's, ``window_end`` its last
        unit's; with ``participant_id`` the key's prediction key) and
        ``n_units``.
    X : pandas.DataFrame
        The pooled columns, ``float64``, aligned to :attr:`keys`.
    missing : pandas.DataFrame
        ``bool``, the columns of :attr:`X`: True where the key's pooled value is
        missing (none of its units has one; a pooled SD from fewer than
        :data:`POOLED_SD_MIN_UNITS` units), before any imputation.
    key_of_unit : numpy.ndarray
        For each unit row given, the position of its key in :attr:`keys`.
    """

    keys: pd.DataFrame
    X: pd.DataFrame
    missing: pd.DataFrame
    key_of_unit: np.ndarray

    def positions(self, unit_positions: np.ndarray) -> np.ndarray:
        """The keys (positions in :attr:`keys`, sorted) of some of the units given, by their positions."""
        return np.unique(self.key_of_unit[np.asarray(unit_positions, dtype="int64")])


def pool(X: pd.DataFrame, units: pd.DataFrame, *, level: str, pool: str) -> Pooled:
    """A table of per-unit inputs pooled to one row per scoring key (module docstring, *Pooling*).

    Parameters
    ----------
    X : pandas.DataFrame
        The units' input rows (:meth:`TableInputs.take`), one per row of
        ``units``, in its order; float columns, missing as NaN.
    units : pandas.DataFrame
        The units, with the scoring key's columns of ``level``
        (``occasion_id`` at ``occasion``, ``tasks.units.with_occasions``) and
        ``window_start``/``window_end``. A null ``session_id`` is one unnamed
        session, as it is for a coverage block.
    level : str
        The task's level (``models.schema.LEVELS``): whose units are pooled.
    pool : str
        One of :data:`POOLS`.

    Returns
    -------
    Pooled

    Raises
    ------
    ValueError
        An unknown pooling, rows that are not one per unit, or a unit with no
        scoring key.
    """
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {list(POOLS)}, got {pool!r}")
    if len(X) != len(units):
        raise ValueError(f"{len(X)} input row(s) for {len(units)} unit(s): pooling reads one row per unit")
    key = models_schema.scoring_key(level)
    lacking = [c for c in key if c not in units.columns]
    if lacking:
        raise ValueError(f"the units carry no {lacking}: level {level!r} pools by {key}")
    frame = units[key].astype("string").reset_index(drop=True)
    if level == "occasion" and frame[schema.OCCASION_COLUMN].isna().any():
        raise ValueError("a unit belongs to no occasion at level 'occasion'")
    frame = frame.fillna("\x00none")
    codes, uniques = pd.MultiIndex.from_frame(frame).factorize()
    order = pd.unique(codes)  # the keys in the order of their first unit
    rank = np.empty(len(uniques), dtype="int64")
    rank[order] = np.arange(len(order))
    key_of_unit = rank[codes]
    n_keys = len(order)
    values = X.reset_index(drop=True).astype("float64")
    columns = list(values.columns)
    grouped = values.groupby(key_of_unit, sort=True)
    means = grouped.mean().reindex(range(n_keys))
    counts = grouped.count().reindex(range(n_keys)).fillna(0).astype("int64")
    pooled = [means[columns]]
    if pool == "mean_sd":
        sd = grouped.std(ddof=1).reindex(range(n_keys))[columns]
        sd = sd.where(counts[columns] >= POOLED_SD_MIN_UNITS)
        pooled.append(sd.rename(columns={c: f"{c}{POOLED_SD_SUFFIX}" for c in columns}))
    out = pd.concat(pooled, axis=1).reset_index(drop=True).astype("float64")
    spans = units[["window_start", "window_end"]].reset_index(drop=True).groupby(key_of_unit, sort=True).agg(
        window_start=("window_start", "min"), window_end=("window_end", "max"))
    first = np.zeros(n_keys, dtype="int64")
    first[key_of_unit[::-1]] = np.arange(len(key_of_unit))[::-1]  # each key's first unit
    keyed = units[key].reset_index(drop=True).iloc[first].reset_index(drop=True)
    keys = pd.concat([keyed, spans.reset_index(drop=True)], axis=1)
    keys["n_units"] = np.bincount(key_of_unit, minlength=n_keys).astype("int64")
    keys["window_start"] = keys["window_start"].astype("datetime64[ns]")
    keys["window_end"] = keys["window_end"].astype("datetime64[ns]")
    return Pooled(keys=keys, X=out, missing=out.isna(), key_of_unit=key_of_unit)


def pooling_report(pooled: Pooled, positions: np.ndarray | None = None) -> dict[str, t.Any]:
    """What a set of pooled keys is made of: their count, units per key, and the shares imputed.

    ``positions`` (keys of :attr:`Pooled.keys`) narrows it to a subset, every
    key by default. Returns ``{"n_keys", "units_per_key": {"median", "min",
    "max"}, "imputed_share": {column: share}, "any_imputed_share"}``: plain,
    exact numbers (individual-level aggregates, recorded with the experiment).
    """
    where = np.arange(len(pooled.keys)) if positions is None else np.asarray(positions, dtype="int64")
    units = pooled.keys["n_units"].to_numpy()[where]
    missing = pooled.missing.iloc[where]
    n = int(len(where))
    return {
        "n_keys": n,
        "units_per_key": ({"median": float(np.median(units)), "min": int(units.min()), "max": int(units.max())}
                          if n else {"median": None, "min": None, "max": None}),
        "imputed_share": {c: (float(missing[c].mean()) if n else None) for c in missing.columns},
        "any_imputed_share": float(missing.any(axis=1).mean()) if n and len(missing.columns) else 0.0,
    }

