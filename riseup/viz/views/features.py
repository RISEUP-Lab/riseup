"""One participant's window-level features, from a feature set in ``features/<slug>/``.

**Window QC is always on the page, and it is placed where it applies.**
``qc_pass`` says whether a window's *rhythm* (circadian) columns are usable --
nothing more. ``mean``/``sd``/``cv`` are computed on every window whatever it
says (``windowing/classical.py``), so a summary point is never styled as
failed because its window failed the rhythm checks. The rhythm checks get
their own lane under the panels, one mark per window. The one reason that
touches every column is a clock change inside the window (``DST_TRANSITION``):
its values are kept but distorted, so such a window is drawn hollow in every
panel.

**"Not applicable" is a property of the set, not of a window.** When a set's
windows are shorter than the valid days the circadian features need, the sweep
reports ``CIRCADIAN_NOT_APPLICABLE`` for every window, decided before any
epoch was read. That is a non-question, not a failed answer, so the page
says it once, as a sentence -- with the one thing that
would unlock the measures, or, where this recording is too short for any set
to give them, that plainly -- and draws no lane of grey that says nothing.

**Windows overlap, and the page says so.** A window is drawn at its middle,
joined to the next one only when that one starts one step later in the same
session: that is how the sweep places windows inside a coverage block, so a
hole in the recording breaks the line. Clock-time features (an acrophase, the
start of L5 or M10) wrap at midnight and are never joined.

**Provenance travels onto the figure**: the set's slug
is in the figure's title, the cosinor axes name the transform their values are
in, and a saved figure's sidecar carries the set's whole ``config.json``.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.io import paths
from riseup.preprocessing.tables import coverage as coverage_table
from riseup.preprocessing.windowing import classical
from riseup.viz import palette
from riseup.viz.views import preprocess as preprocess_view
from riseup.viz.views import recording as recording_view
from riseup.viz.words import plural

if t.TYPE_CHECKING:  # pragma: no cover
    import pyarrow.fs

# --------------------------------------------------------------------------
# The features, in words
# --------------------------------------------------------------------------

#: The daily-rhythm (circadian) columns, in the order offered. The columns
#: ``qc_pass`` speaks for; a test holds this equal to the sweep's own set.
RHYTHM_FEATURES: tuple[str, ...] = (
    "IS", "IV", "RA", "L5", "L5_onset", "M10", "M10_onset",
    "cosinor_profile_mesor", "cosinor_profile_amplitude", "cosinor_profile_acrophase_h",
    "cosinor_profile_r2",
    "cosinor_series_mesor", "cosinor_series_amplitude", "cosinor_series_acrophase_h",
    "cosinor_series_r2",
)

#: The summary (descriptive) columns, computed on every window.
SUMMARY_FEATURES: tuple[str, ...] = ("mean", "sd", "cv")

#: Features whose value is a clock time in hours, drawn 0-24 and never joined.
CLOCK_FEATURES: frozenset[str] = frozenset(
    {"L5_onset", "M10_onset", "cosinor_profile_acrophase_h", "cosinor_series_acrophase_h"}
)

#: Offered by default, where this person has values: the summary mean and the
#: three classic non-parametric rhythm measures. At most :data:`MAX_PANELS`.
DEFAULT_FEATURES: tuple[str, ...] = ("mean", "IS", "IV", "RA")

#: The most features drawn at once, as in the Signal view.
MAX_PANELS: int = 4

#: What each feature is, for a reader who has not met it.
FEATURE_HELP: dict[str, str] = {
    "mean": "The average of the signal over the window.",
    "sd": "How much the signal varies around its average over the window.",
    "cv": "The standard deviation divided by the mean: variation relative to the level.",
    "IS": "Interdaily stability: how alike the days are to each other. 1 is the same "
          "pattern every day; near 0 is no repeating daily pattern.",
    "IV": "Intradaily variability: how fragmented the day is, hour to hour. Higher means "
          "more switching between rest and activity.",
    "RA": "Relative amplitude: the contrast between the most active 10 hours and the least "
          "active 5. Near 1 is a strong rhythm.",
    "L5": "The average level in the least-active 5 hours of the average day.",
    "L5_onset": "When the least-active 5 hours start, as a clock time.",
    "M10": "The average level in the most-active 10 hours of the average day.",
    "M10_onset": "When the most-active 10 hours start, as a clock time.",
    "cosinor_profile_mesor": "A 24-hour wave fitted to the average day: its middle level.",
    "cosinor_profile_amplitude": "A 24-hour wave fitted to the average day: half its "
                                 "peak-to-trough height.",
    "cosinor_profile_acrophase_h": "A 24-hour wave fitted to the average day: the clock time "
                                   "of its peak.",
    "cosinor_profile_r2": "How well a 24-hour wave fits the average day (0 to 1).",
    "cosinor_series_mesor": "A 24-hour wave fitted to every hour of the window: its middle "
                            "level.",
    "cosinor_series_amplitude": "A 24-hour wave fitted to every hour of the window: half its "
                                "peak-to-trough height.",
    "cosinor_series_acrophase_h": "A 24-hour wave fitted to every hour of the window: the "
                                  "clock time of its peak.",
    "cosinor_series_r2": "How well a 24-hour wave fits every hour of the window (0 to 1).",
}


def transform_unit(transform: str | None, unit: str) -> str:
    """The unit a cosinor value is in, after ``cosinor_transform``.

    Keyed by ``cosinor.TRANSFORMS``; a test holds the two together.
    """
    return {
        "log_mg_plus_1": "log(1 + mg)",
        "log1p": f"log(1 + {unit})",
        "raw": unit,
    }.get(transform or "", unit if transform is None else str(transform))


def feature_label(feature: str, config: t.Mapping[str, t.Any], transform: str | None = None) -> str:
    """A feature's axis label, with the unit its values are in."""
    signal = str(config.get("signal_column", ""))
    unit = recording_view.CHANNEL_UNITS.get(signal, signal)
    res = config.get("epoch_length_s")
    # Only a count depends on the epoch it is counted over (steps per hour); a
    # level (movement in g, pulse rate in bpm) is the same whatever the epoch.
    per = (f" per {recording_view.resolution_label(int(res))} epoch"
           if res and signal in classical.COUNT_LIKE_SIGNALS else "")
    t_unit = transform_unit(transform or config.get("cosinor_transform"), unit)
    fixed = {
        "mean": f"Mean ({unit}{per})",
        "sd": f"Standard deviation ({unit}{per})",
        "cv": "Coefficient of variation (sd ÷ mean)",
        "IS": "Interdaily stability (0–1)",
        "IV": "Intradaily variability",
        "RA": "Relative amplitude (0–1)",
        "L5": f"Least-active 5 h ({unit})",
        "L5_onset": "Least-active 5 h start (clock time)",
        "M10": f"Most-active 10 h ({unit})",
        "M10_onset": "Most-active 10 h start (clock time)",
    }
    if feature in fixed:
        return fixed[feature]
    for fit, words in (("profile", "average day"), ("series", "every hour")):
        prefix = f"cosinor_{fit}_"
        if feature.startswith(prefix):
            part = feature[len(prefix):]
            what = {
                "mesor": f"middle level ({t_unit})",
                "amplitude": f"amplitude ({t_unit})",
                "acrophase_h": "peak (clock time)",
                "r2": "fit (R², 0–1)",
            }.get(part, part)
            return f"Cosinor, {words}: {what}"
    return feature


#: Every ``config.json`` setting in words: ``key -> (label, explanation)``.
#: The Features pane of Preprocess asks for the undefaulted ones with the same
#: words, so what a set says it was computed with is what the user was asked.
#: **The one map of the four window settings** (resolution, window length, step,
#: longest gap bridged): Preprocess ▸ Features, Study design ③ and Explore ▸
#: Features all read their labels and help from here, and a test refuses a
#: second copy of a label anywhere in ``riseup/viz`` or ``riseup/dashboard``.
CONFIG_WORDS: dict[str, tuple[str, str]] = {
    "signal_column": ("Signal", "The channel of the canonical tables the windows summarise."),
    "epoch_length_s": ("Resolution", "How often the signal has a value: at 1-minute resolution, one value "
                                     "per minute, so 1,440 values a day. Each value summarises the device's "
                                     "own, much faster measurements over that minute."),
    "length": ("Window length (days)", "How many whole days one window covers."),
    "step_size": ("Window step (days)", "How many days after one window starts the next one starts. "
                                        "Equal to the window length: back to back. Shorter: the windows "
                                        "overlap."),
    "max_gap_days": (
        "Longest gap bridged (days)",
        "The longest run of days with no recording that still counts as one continuous stretch. "
        "A longer gap ends the stretch, and no window crosses it. 0 bridges no gap. Days go "
        "missing when the device records nothing that day: its battery is flat or it is switched "
        "off. A day the device recorded while not worn is not missing here: how much of each "
        "window was worn is checked separately. The rule of thumb is to "
        "bridge the noise and break on the signal: one missing day is usually a charging gap, "
        "while a long one may be part of what you study. There is no default, because the right "
        "value depends on how your participants wore their devices.",
    ),
    "respect_sessions": ("Windows stay inside one session", "Whether a window may run from one "
                                                             "recording session into the next."),
    "descriptive_gate": (
        "Which epochs enter mean, sd and cv",
        "**Only epochs worn** (worn): only the epochs the data shows were worn. **Every epoch "
        "not measured as off the body** (observed): also the epochs whose wear could not be "
        "told, which keeps participants whose device cannot tell wear at all. The circadian "
        "features are unaffected: they always use worn hours.",
    ),
    "hourly_wear_rule": (
        "When an hour counts as worn (circadian features)",
        "**As the tables say** (flag): when the tables' wear flag says so. **Also any hour with "
        "a reading above zero** (flag_or_signal): offered only for step counts, where a step "
        "means the wrist moved.",
    ),
    "circadian_definitions": (
        "Circadian formulas",
        "Which version of the circadian feature formulas (cosinor, IS, IV, RA, L5, M10) computed "
        "this set. Sets computed with different versions are not comparable, so a set is never "
        "added to under a newer version: it is recomputed.",
    ),
    "max_signal_value": (
        "Ceiling on the signal",
        "The highest value one epoch of the chosen signal can believably take, in the signal's "
        "own unit. Higher values are treated as failed measurements: blanked and counted, never "
        "averaged. One impossible value can move a week's mean many times over, and the quality "
        "checks look at how much was recorded, not at the values. Tick **No ceiling** only if "
        "your data has no known artefact.",
    ),
    "cosinor_transform": (
        "Transform before fitting the cosinor",
        "**log(movement in mg + 1)** (log_mg_plus_1): GGIR's usual rule for movement. "
        "**log(value + 1)** (log1p): the same for counts such as steps. **No "
        "transform** (raw): the values as they are. Only the ones valid for this signal are "
        "offered.",
    ),
    "min_wear_fraction_per_hour": ("Share of an hour that must be worn", "An hour counts "
                                   "towards the circadian features only when worn for at least "
                                   "this share of it (0.5 is half the hour)."),
    "min_valid_hours_per_day": ("Hours worn for a valid day", "A day counts as valid only "
                                "when the device was worn for at least this many hours in it."),
    "min_valid_days_per_window": (
        "Valid days the circadian features need",
        "A window with fewer valid days gets no circadian features; its average and variability "
        f"are still computed. At least {classical.MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW}.",
    ),
    "min_populated_profile_bins": ("Hours of the day that must be covered", "Of the 24 hours "
                                   "of the average day, at least this many must have data for "
                                   "the circadian features."),
    "timezone": ("Time zone (optional)", "The zone the recordings were made in, such as "
                                         "Europe/London. Left empty, the daylight-saving check is "
                                         "not run, which is not the same as passing it."),
}


def resolution_words(epoch_lengths: t.Iterable[int]) -> str:
    """The Resolution help for the resolutions a page offers, each with its values a day. **Pure.**

    :data:`CONFIG_WORDS` defines resolution by an example (1-minute); a page
    offering only other resolutions explains those instead, so its help never
    describes a choice it does not offer: ``[3600]`` gives "at 1-hour
    resolution, one value per hour, so 24 values a day". With none, the
    definition itself.
    """
    parts, over = [], "that time"
    for seconds in sorted({int(s) for s in epoch_lengths}):
        span = preprocess_view.duration_words(seconds)  # "1 hour", "15 minutes"
        n, unit = span.split(" ", 1)
        every = f"per {unit}" if n == "1" else f"every {span}"
        parts.append(f"at {n}-{unit.removesuffix('s')} resolution, one value {every}, so "
                     f"{plural(86_400 // seconds, 'value')} a day")
        over = f"that {unit}" if n == "1" else "that time"
    if not parts:
        return CONFIG_WORDS["epoch_length_s"][1]
    return ("How often the signal has a value: " + "; ".join(parts) + ". Each value summarises the device's "
            f"own, much faster measurements over {over if len(parts) == 1 else 'that time'}.")

# --------------------------------------------------------------------------
# The window QC, in words
# --------------------------------------------------------------------------

#: The lane's precedence when a window has several reasons: the first one it
#: has wins its colour. Every reason still counts in :attr:`FeatureWindows.qc_lines`.
LANE_ORDER: tuple[str, ...] = (
    classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE,
    classical.QC_REASON_INSUFFICIENT_VALID_DAYS,
    classical.QC_REASON_INSUFFICIENT_PROFILE_BINS,
    classical.QC_REASON_DST_TRANSITION,
)
LANE_PASS = "pass"


def set_label(config: t.Mapping[str, t.Any], slug: str) -> str:
    """A feature set in words, from its own ``config.json``."""
    signal = config.get("signal_column")
    if not signal:
        return slug
    parts = [recording_view.CHANNEL_LABELS.get(signal, str(signal))]
    length, step = config.get("length"), config.get("step_size")
    if length:
        day = "1-day windows" if int(length) == 1 else f"{int(length)}-day windows"
        if step:
            s = int(step)
            day += ", starting 1 day apart" if s == 1 else f", starting {s} days apart"
        parts.append(day)
    if config.get("epoch_length_s"):
        parts.append(f"at {preprocess_view.duration_adjective(int(config['epoch_length_s']))} resolution")
    return " · ".join(parts)


def set_line(feature_set: "SetChoice | preprocess_view.FeatureSet") -> str:
    """A feature set in words (:func:`set_label`) with its state, as the Dataset and Preprocess tabs list it.

    A set not yet finished, or computed from an earlier build of the tables,
    says so in brackets after its words.
    """
    notes = []
    if not feature_set.complete:
        notes.append("not finished")
    if feature_set.from_earlier_build:
        notes.append("computed from an earlier build of the tables")
    label = set_label(feature_set.config, feature_set.slug)
    return label + (f" ({'; '.join(notes)})" if notes else "")


def config_rows(config: t.Mapping[str, t.Any]) -> list[tuple[str, str, str]]:
    """Every setting a set was computed with: ``(label, value, explanation)``."""
    rows = []
    for key in (*features_io.CONFIG_KEYS, "timezone", "deployment_regime"):
        if key not in config:
            continue
        label, words = CONFIG_WORDS.get(key, (key, ""))
        value = config[key]
        if key == "epoch_length_s" and value is not None:
            value = recording_view.resolution_label(int(value))
        elif key == "max_signal_value" and value is None:
            value = "no ceiling"
        elif isinstance(value, bool):
            value = "yes" if value else "no"
        elif value is None:
            value = "not set"
        rows.append((label, str(value), words))
    return rows


# --------------------------------------------------------------------------
# Choosing a set
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SetChoice:
    """A feature set on the root, as the set picker offers it."""

    slug: str
    label: str
    config: dict
    complete: bool
    from_earlier_build: bool | None


def feature_sets(
    root: paths.StorePath, *, filesystem: "pyarrow.fs.FileSystem | None" = None
) -> tuple[SetChoice, ...]:
    """Every feature set on the root, finished or not, from listings and ``config.json``."""
    summary = preprocess_view.store_summary(root, filesystem=filesystem)
    return tuple(
        SetChoice(f.slug, set_label(f.config, f.slug), dict(f.config), f.complete,
                  f.from_earlier_build)
        for f in summary.feature_sets
    )


# --------------------------------------------------------------------------
# One person's windows
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PersonWindows:
    """One participant's rows of both tables of a set, joined on the window key."""

    participant_id: str
    slug: str
    config: dict
    frame: pd.DataFrame
    files: tuple[tuple[str, paths.StorePath], ...]


def read_person_windows(
    root: paths.StorePath,
    participant_id: str,
    slug: str,
    *,
    filesystem: "pyarrow.fs.FileSystem | None" = None,
) -> PersonWindows:
    """Read one participant's windows: the one shard that holds them, not the cohort."""
    root = paths.location(root, filesystem)
    config = features_io.read_config(root, slug, filesystem=filesystem) or {}
    tables = features_io.read_feature_tables(
        root, slug, participant_ids=[participant_id], filesystem=filesystem
    )
    feats, qc = tables["windowed_features"], tables["window_qc"]
    key = list(features_io.FEATURE_KEY)
    qc_only = [c for c in qc.columns if c not in feats.columns or c in key]
    frame = feats.merge(qc[qc_only], on=key, how="outer").sort_values("window_start")

    files: list[tuple[str, paths.StorePath]] = [
        ("config", features_io.config_path(root, slug))
    ]
    index = features_io.read_shard_index(root, slug, filesystem=filesystem)
    if index is not None:
        hit = index.loc[index["participant_id"].astype(str) == str(participant_id), "shard_idx"]
        if len(hit):
            fmt = canonical.resolve_format(root, None, filesystem)
            for table in features_io.FEATURE_TABLES:
                files.append((table, features_io.shard_path(
                    root, slug, table, int(hit.iloc[0]), tabular_format=fmt
                )))
    return PersonWindows(participant_id, slug, dict(config), frame.reset_index(drop=True),
                         tuple(files))


@dataclasses.dataclass(frozen=True)
class FeaturePanel:
    """One feature over the windows (``NaN`` = no value)."""

    feature: str
    label: str
    values: np.ndarray
    clock: bool


@dataclasses.dataclass(frozen=True)
class FeatureWindows:
    """What the feature explorer draws, for one person and one set.

    Attributes
    ----------
    windows : pandas.DataFrame
        One row per window: ``window_start``, ``window_end``, ``mid``,
        ``session_id``, ``lane`` (a reason of :data:`LANE_ORDER` or
        :data:`LANE_PASS`), ``dst`` and ``joined`` (drawn joined to the
        previous window).
    applicable : bool
        Whether the circadian features were asked of this set at all.
    offered : tuple of str
        Features the picker offers: the summary ones with values, and the
        rhythm ones when the set is applicable.
    """

    participant_id: str
    slug: str
    set_label: str
    config: dict
    windows: pd.DataFrame
    values: pd.DataFrame
    applicable: bool
    offered: tuple[str, ...]
    step_days: int
    length_days: int

    @property
    def empty(self) -> bool:
        return self.windows.empty

    def default_features(self) -> tuple[str, ...]:
        """:data:`DEFAULT_FEATURES` this person has values for, else the first offered."""
        chosen = tuple(
            f for f in DEFAULT_FEATURES
            if f in self.offered and f in self.values and self.values[f].notna().any()
        )
        return chosen or self.offered[:1]


def _lane(reasons: str) -> str:
    codes = {c for c in str(reasons or "").split(",") if c}
    for code in LANE_ORDER:
        if code in codes:
            return code
    return LANE_PASS


def feature_windows(
    person: PersonWindows,
    *,
    session: str | None = None,
    dates: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> FeatureWindows:
    """Lay one person's windows out for the explorer.

    Parameters
    ----------
    person : PersonWindows
    session : str, optional
        Keep only the windows of this session.
    dates : (Timestamp, Timestamp), optional
        Keep only the windows that start on or after the first and before the
        second (the first day and the day after the last of the dates shown).
    """
    config = person.config
    frame = person.frame
    if session is not None and "session_id" in frame.columns:
        frame = frame[frame["session_id"].astype("string") == session]
    if dates is not None:
        starts = pd.to_datetime(frame["window_start"])
        frame = frame[(starts >= dates[0]) & (starts < dates[1])]
    frame = frame.sort_values("window_start").reset_index(drop=True)
    length = int(config.get("length") or 0)
    step = int(config.get("step_size") or 1)

    reasons = frame.get("qc_fail_reasons", pd.Series("", index=frame.index)).fillna("")
    sessions = frame.get("session_id", pd.Series(pd.NA, index=frame.index)).astype("string")
    starts = pd.to_datetime(frame["window_start"]) if len(frame) else pd.Series(dtype="datetime64[ns]")
    ends = pd.to_datetime(frame["window_end"]) if len(frame) else pd.Series(dtype="datetime64[ns]")
    joined = np.zeros(len(frame), dtype=bool)
    if len(frame) > 1:
        same_step = (starts.diff() == pd.Timedelta(days=step)).to_numpy()
        same_session = (sessions.fillna("") == sessions.fillna("").shift()).to_numpy()
        joined = same_step & same_session
        joined[0] = False
    windows = pd.DataFrame({
        "window_start": starts,
        "window_end": ends,
        "mid": starts + (ends - starts) / 2,
        "session_id": sessions,
        "lane": [_lane(r) for r in reasons],
        "reasons": reasons.to_numpy(),
        "dst": [classical.QC_REASON_DST_TRANSITION in str(r).split(",") for r in reasons],
        "joined": joined,
    })

    if len(frame):
        applicable = not any(
            classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE in str(r).split(",") for r in reasons
        )
    else:
        applicable = classical.circadian_applies(length, int(config.get("min_valid_days_per_window") or 0))
    offered = tuple(
        f for f in SUMMARY_FEATURES if f in frame.columns and frame[f].notna().any()
    ) + (tuple(f for f in RHYTHM_FEATURES if f in frame.columns) if applicable else ())
    values = frame[[f for f in (*SUMMARY_FEATURES, *RHYTHM_FEATURES) if f in frame.columns]]
    return FeatureWindows(
        participant_id=person.participant_id,
        slug=person.slug,
        set_label=set_label(config, person.slug),
        config=dict(config),
        windows=windows,
        values=values.reset_index(drop=True),
        applicable=applicable,
        offered=offered,
        step_days=step,
        length_days=length,
    )


def panels(view: FeatureWindows, chosen: t.Sequence[str]) -> list[FeaturePanel]:
    """The panels for ``chosen`` features, in the order given.

    Raises
    ------
    ValueError
        No feature, more than :data:`MAX_PANELS`, or one the set does not offer.
    """
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        raise ValueError("Choose at least one feature.")
    if len(chosen) > MAX_PANELS:
        raise ValueError(f"At most {MAX_PANELS} features can be drawn at once.")
    missing = [f for f in chosen if f not in view.offered]
    if missing:
        raise ValueError(f"This feature set does not offer {', '.join(missing)}.")
    transform = None
    if "cosinor_transform" in view.values.columns:
        known = view.values["cosinor_transform"].dropna()
        transform = str(known.iloc[0]) if len(known) else None
    return [
        FeaturePanel(
            feature=f,
            label=feature_label(f, view.config, transform),
            values=view.values[f].astype("float64").to_numpy(),
            clock=f in CLOCK_FEATURES,
        )
        for f in chosen
    ]


def reasons_words(reasons: str) -> str:
    """A window's ``qc_fail_reasons`` in words (the palette's labels), ``"passed"`` if none."""
    codes = [c for c in str(reasons or "").split(",") if c]
    if not codes:
        return "passed"
    return "; ".join(
        palette.WINDOW_QC_REASON[c].label if c in palette.WINDOW_QC_REASON else c for c in codes
    )


def window_table(view: FeatureWindows, chosen: t.Sequence[FeaturePanel]) -> pd.DataFrame:
    """The windows in words: first and last day, the rhythm checks, the chosen features."""
    w = view.windows
    table = pd.DataFrame({
        "First day": w["window_start"].dt.strftime("%a %d %b %Y"),
        "Last day": (w["window_end"] - pd.Timedelta(days=1)).dt.strftime("%a %d %b %Y"),
        "Rhythm checks": [reasons_words(r) for r in w["reasons"]],
    })
    if view.windows["session_id"].notna().any():
        table.insert(0, "Session", w["session_id"].to_numpy())
    for panel in chosen:
        table[panel.label] = panel.values
    return table.reset_index(drop=True)


# --------------------------------------------------------------------------
# Sentences
# --------------------------------------------------------------------------


def overlap_note(view: FeatureWindows) -> str:
    """How to read the points: where a window sits and how much neighbours share."""
    length, step = view.length_days, view.step_days
    if length <= 1:
        return "Each point is one day, placed at its middle."
    head = f"Each point is one {length}-day window, placed at its middle."
    if step >= length:
        return head + " Windows do not overlap."
    shared = length - step
    return (
        f"{head} Windows start {plural(step, 'day')} apart, so neighbouring points share "
        f"{shared} of their {length} days and are not separate measurements."
    )


def qc_lines(view: FeatureWindows) -> list[str]:
    """The window QC in sentences, every reason counted (a window with two counts twice)."""
    w = view.windows
    if w.empty:
        return []
    n = len(w)
    lines = [f"{plural(n, 'window')}."]
    if not view.applicable:
        return lines
    passed = int((w["lane"] == LANE_PASS).sum())
    lines[0] += f" The circadian features are usable in {passed:,}."
    counts = {code: 0 for code in LANE_ORDER}
    for reasons in w["reasons"]:
        for code in {c for c in str(reasons).split(",") if c}:
            counts[code] = counts.get(code, 0) + 1
    c = view.config
    if counts[classical.QC_REASON_INSUFFICIENT_VALID_DAYS]:
        lines.append(
            f"In {counts[classical.QC_REASON_INSUFFICIENT_VALID_DAYS]:,}, the window had too few "
            f"valid days: this set requires {c.get('min_valid_days_per_window')} valid days in "
            f"a {view.length_days}-day window."
        )
    if counts[classical.QC_REASON_INSUFFICIENT_PROFILE_BINS]:
        lines.append(
            f"In {counts[classical.QC_REASON_INSUFFICIENT_PROFILE_BINS]:,}, too few hours of the "
            f"day had data: this set requires {c.get('min_populated_profile_bins')} of 24."
        )
    if counts[classical.QC_REASON_DST_TRANSITION]:
        lines.append(
            f"In {counts[classical.QC_REASON_DST_TRANSITION]:,}, the clocks changed inside the "
            "window: its values are kept (drawn hollow) but should not be used in a primary "
            "analysis."
        )
    return lines


def _longest_stretch(rec: recording_view.Recording, config: t.Mapping[str, t.Any]) -> int | None:
    """The most whole days any stretch holds, under the set's own gap budget.

    Whole days, as the sweep places windows (``classical.block_whole_days``, as
    the Preprocess pane counts them): a session from Monday noon to Wednesday
    noon spans three calendar days and holds one whole day, so it holds no
    window longer than one day. Read from the coverage table of this person's
    epochs, built as the store builds it (``tables/coverage``).

    ``None`` when the set's ``config.json`` does not say how its windows were
    placed (``max_gap_days``, ``respect_sessions``): both decide the answer and
    neither has a default, so the notes then say less rather than guess.
    """
    if config.get("max_gap_days") is None or config.get("respect_sessions") is None:
        return None
    if rec.epochs.empty:
        return 0
    blocks = classical.block_whole_days(
        coverage_table.build_coverage_table(rec.epochs, rec.epoch_length_s),
        max_gap_days=int(config["max_gap_days"]),
        respect_sessions=bool(config["respect_sessions"]),
        deployment_regime=rec.deployment_regime,
    )
    return int(blocks["whole_days"].max()) if len(blocks) else 0


def rhythm_days_needed(config: t.Mapping[str, t.Any]) -> int:
    """The valid days a set's circadian features need: its ``min_valid_days_per_window``, or the sweep's floor
    (``classical.MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW``) where its ``config.json`` names none."""
    return int(config.get("min_valid_days_per_window") or classical.MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW)


def circadian_asked(config: t.Mapping[str, t.Any]) -> bool:
    """Whether a set's windows can hold the circadian features at all, from its ``config.json`` alone.

    ``classical.circadian_applies`` on the set's ``length`` and ``min_valid_days_per_window``: arithmetic on the
    settings, decided before an epoch is read, the same for every person (the set-level form of
    :attr:`FeatureWindows.applicable`). A config naming no ``length`` says nothing against them: ``True``.
    """
    length = config.get("length")
    if length is None:
        return True
    return classical.circadian_applies(int(length), int(config.get("min_valid_days_per_window") or 0))


def not_calculated_words(length_days: int, need: int) -> str:
    """The sentence saying a set has no circadian features, and why: the one wording, said for a person's windows
    (:func:`not_applicable_note`) and for a set on the Models tab, each adding its own tail.

    ``need`` is :func:`rhythm_days_needed`: a window spans at most its ``length`` valid days, so windows shorter than
    ``need`` days can hold none (``classical.circadian_applies``)."""
    return (
        "This feature set has no circadian features (stability, variability, amplitude, cosinor): they need "
        f"windows of at least {plural(need, 'day')}, and its windows are {plural(length_days, 'day')} long."
    )


def not_applicable_note(view: FeatureWindows, rec: recording_view.Recording) -> str | None:
    """Why this set has no circadian features, and what would give them (``None`` if it has)."""
    if view.applicable:
        return None
    need = rhythm_days_needed(view.config)
    head = (
        f"{not_calculated_words(view.length_days, need)} That was a choice made when the set was computed, "
        "not a problem with this recording."
    )
    longest = _longest_stretch(rec, view.config)
    floor = classical.MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW
    if longest is not None and longest < floor:
        # Two numbers, said as two: ``need`` is this set's own threshold of valid days (its
        # ``min_valid_days_per_window``), ``floor`` the fewest any set may ask for.
        fewest = (f"A feature set may ask for fewer valid days than this one's {need}, but never fewer than "
                  f"{floor}" if need > floor else f"No feature set computes them from fewer than {floor} valid days")
        return (f"{head} This recording's longest stretch holds {plural(longest, 'whole day')}. {fewest}, so no "
                "feature set will give them.")
    return (
        f"{head} To see them, compute a set with windows of {need} days or more on "
        "**Preprocess ▸ Features**."
    )


def absent_note(
    participant_id: str, config: t.Mapping[str, t.Any], rec: recording_view.Recording
) -> str:
    """Why this person has no windows in the set, as far as it can be measured."""
    head = f"{participant_id} has no windows in this feature set."
    length = int(config.get("length") or 0)
    longest = _longest_stretch(rec, config)
    if length and longest is not None and longest < length:
        return (f"{head} Their longest continuous stretch holds {plural(longest, 'whole day')}, "
                f"fewer than the set's {length}-day windows need.")
    return head


__all__ = [
    "CLOCK_FEATURES",
    "CONFIG_WORDS",
    "DEFAULT_FEATURES",
    "FEATURE_HELP",
    "FeaturePanel",
    "FeatureWindows",
    "LANE_ORDER",
    "LANE_PASS",
    "MAX_PANELS",
    "PersonWindows",
    "RHYTHM_FEATURES",
    "SUMMARY_FEATURES",
    "SetChoice",
    "absent_note",
    "circadian_asked",
    "config_rows",
    "feature_label",
    "feature_sets",
    "feature_windows",
    "not_applicable_note",
    "not_calculated_words",
    "overlap_note",
    "panels",
    "qc_lines",
    "read_person_windows",
    "resolution_words",
    "reasons_words",
    "rhythm_days_needed",
    "window_table",
    "set_label",
    "transform_unit",
]
