"""The demo datasets' shared cohort model: invented people, their planned days and nights, the planted effects.

Every demo root starts here. :func:`draw_people` invents a cohort and its
**traits** (a group, a hidden subtype, sex, age, and latent baselines such as
a person's usual steps per day); :func:`plan` turns those traits and each
day's **severity** (0 well, 1 the depth of an episode) into that day's
**plan**: the steps walked, how flat the day's activity is, the resting heart
rate, the skin-temperature rhythm and the tonic skin conductance, and each
night's sleep window, awake minutes and awakenings. ``minutes.render`` turns a
plan into minutes; each root renders the minutes into its own form.

Nothing here is anyone's data, and **no planted effect has clinical meaning**.

The planted effects, all of them
--------------------------------
:data:`EFFECTS` holds every coefficient. For a case (``case`` 1, else 0) on a
day of severity ``s``:

- steps per day ``x exp(steps_case * case + steps_severity * s)``, with day
  noise and fewer at the weekend;
- the day's activity profile flatter by ``flatness_case * case +
  flatness_severity * s``;
- the resting heart rate higher by ``rhr_case * case + rhr_severity * s``;
- the sleep midpoint later, and the night-to-night spread of sleep timing
  wider;
- more minutes awake inside the sleep window, the window lengthening by as
  many, so that total sleep time is a **planted null**;
- a smaller skin-temperature amplitude and a lower tonic skin conductance with
  severity.

Beside them the generator plants exactly these dependencies, so nothing else
can be read as a finding: the hidden subtype on the usual steps per day
(:data:`SUBTYPE_SHIFTS`), age on ``steps_base``, the weekend on steps and the
sleep midpoint, and severity on :func:`symptom_score`. A root decides who has
an episode (only cases do), so ``group`` predicts severity there.

The hidden subtype
------------------
:data:`SUBTYPE_COLUMN` (``lifestyle``: ``less_active`` or ``more_active``) is
drawn independently of group, a quarter of the cohort in each cell, and moves
one thing: the usual steps per day, by ``exp(-0.5)`` or ``exp(+0.5)``. It lives
in the activity level because that is what the platform's own clustering
finds: on the windowed features, standardised, the activity-level block
outweighs every other, so a subtype planted anywhere else (two chronotypes, for
one) is not found. Because the subtype widens the spread of steps, the group
difference in steps is about twice as large within a subtype as across the
cohort.

Stratified traits
-----------------
Every ``(group, subtype)`` cell holds the same number of people, and each
latent trait takes **the same values in every cell**: the ``m`` quantiles
``ndtri((k + 0.5) / m)`` of a standard normal, shuffled within the cell. So a
realised group difference in a latent baseline is exactly zero on any seed,
and a measured group difference comes from the planted effects alone.

Age is dealt rather than repeated, so that every person has an age of their
own where the cohort's size allows it: the cohort's ``n`` ages are evenly
spaced (:func:`ages`, distinct while ``n`` is at most :data:`AGE_SPAN`), and
each block of four consecutive ages gives one to each cell
(:data:`AGE_DEAL`). The controls take a block's youngest and oldest ages and
the cases its middle two, so the two groups' mean ages are exactly equal on any
seed, the controls' ages spread a little wider (a standard deviation of 18.9
years against 15.4 among eight people, 15.14 against 15.12 among 120).
``steps_base`` depends on age, so its quantile is paired with the age's block
the same way in every cell: before the age slope it takes the same values in
every cell of a subtype, and after it the groups' mean ``steps_base`` within a
subtype differs only through the slope across one block's ages: by under
0.05 % among 80 or 120 people, 0.15 % among 60, 0.35 % among 20, 2.4 % among
eight and 7.8 % among four (seed 0; the planted case effect is about −23 %).

Seeds and byte identity
-----------------------
Every draw comes from a ``numpy.random.Generator`` seeded from a
``numpy.random.SeedSequence``: a function's draws for person ``i`` (the row of
``people``, which is sorted by ``participant_id``) from :func:`person_rng`
(``SeedSequence([seed, stream]).spawn(n)[i]``), its other draws from
``SeedSequence([seed, stream])``, each function with its own stream constant
(:data:`PEOPLE_STREAM`, :data:`PLAN_STREAM`, :data:`SCORE_STREAM`). Every float
returned is rounded to a stated number of decimals, and every result of a
transcendental function (``exp``, ``ndtri``) is rounded to a stated grid before
it decides a discrete outcome, so a last-bit difference between two machines'
maths libraries cannot change a stored value except on an exact tie.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd
from scipy import special

#: The two groups, in the order cells are laid out.
GROUPS: tuple[str, ...] = ("control", "case")

#: The participants column holding the hidden subtype, and its levels: a two-level trait, independent of group,
#: that the platform's own clustering is meant to find. Read from here, never spelt elsewhere.
SUBTYPE_COLUMN: str = "lifestyle"
SUBTYPES: tuple[str, ...] = ("less_active", "more_active")
#: The subtype in words, for a participants dictionary: the column, then each level.
SUBTYPE_WORDS: dict[str, str] = {
    SUBTYPE_COLUMN: "Usual activity in daily life, a questionnaire answer at enrolment (invented)",
    "less_active": "Less active in daily life",
    "more_active": "More active in daily life",
}

SEXES: tuple[str, ...] = ("female", "male")

#: The share of each cell drawn ``female``.
FEMALE_SHARE: float = 0.55

#: The age range drawn, in years: a cohort of ``n`` takes the ``n`` ages ``AGE_MIN + AGE_SPAN * (j + 0.5) / n``,
#: rounded half up (:func:`ages`).
AGE_MIN: int = 18
AGE_SPAN: int = 52

#: How each block of four consecutive ages is dealt over the cells, for even and for odd blocks: for each cell, in
#: the order cells are laid out (``(control, less_active)``, ``(control, more_active)``, ``(case, less_active)``,
#: ``(case, more_active)``), its age's position in the block, 0 the youngest. The controls take the outer two ages and
#: the cases the inner two, so the two groups' mean ages are equal over the cohort (rounding to whole years can tip one
#: block's sums by a year either way, but not the cohort's, for every multiple of four up to 2,000 people); each
#: subtype's turn alternates between even and odd blocks, so the subtypes' mean ages are equal when the number of
#: blocks is even, and differ by at most 1.33 years when it is odd and above one (13 years among four people).
AGE_DEAL: tuple[tuple[int, ...], tuple[int, ...]] = ((0, 3, 2, 1), (3, 0, 1, 2))

#: Each function's stream constant, mixed into its seeds so that no two functions (and no two modules) draw
#: from one stream. ``minutes``, the roots and the E4 fixture generator hold their own.
PEOPLE_STREAM: int = 101
PLAN_STREAM: int = 102
SCORE_STREAM: int = 103

#: The grid a transcendental result is rounded to before it is used: 1e-9.
GRID_DECIMALS: int = 9

MINUTES_PER_DAY: int = 1440


@dataclasses.dataclass(frozen=True)
class Trait:
    """One latent trait's distribution: ``mu + sigma * z`` (``normal``) or ``exp(ln mu + sigma * z)``
    (``lognormal``), then clipped to ``[low, high]`` and rounded to ``decimals``."""

    kind: str
    mu: float
    sigma: float
    low: float = -np.inf
    high: float = np.inf
    decimals: int = 4


#: The latent traits, by column, in the order they are drawn. Each subtype shifts some of them
#: (:data:`SUBTYPE_SHIFTS`); ``steps_base`` is then lowered with age (:data:`STEPS_AGE_SLOPE`).
TRAITS: dict[str, Trait] = {
    "steps_base": Trait("lognormal", 8000.0, 0.25, decimals=2),
    "rhr_base": Trait("normal", 64.0, 6.0, 48.0, 85.0, decimals=3),
    "midpoint_min": Trait("normal", 240.0, 45.0, decimals=3),
    "tso_min": Trait("normal", 470.0, 30.0, decimals=3),
    "timing_sd_min": Trait("lognormal", 30.0, 0.35, decimals=3),
    "waso_min": Trait("normal", 30.0, 8.0, 10.0, 60.0, decimals=3),
    "temp_mesor_c": Trait("normal", 33.5, 0.4, decimals=4),
    "temp_amplitude_c": Trait("normal", 0.8, 0.15, 0.3, 1.3, decimals=4),
    "scl_us": Trait("lognormal", 2.0, 0.5, 0.3, 15.0, decimals=4),
}

#: The subtype's one planted dependency: per level, a shift of trait means (a lognormal trait's on the log
#: scale), added before clipping.
SUBTYPE_SHIFTS: dict[str, dict[str, float]] = {"less_active": {"steps_base": -0.5},
                                                "more_active": {"steps_base": 0.5}}

#: ``steps_base`` is multiplied by ``1 - STEPS_AGE_SLOPE * max(0, (age - 40) / 10)``.
STEPS_AGE_SLOPE: float = 0.03

#: The columns :func:`draw_people` returns, in order (the subtype under :data:`SUBTYPE_COLUMN`).
PEOPLE_COLUMNS: tuple[str, ...] = ("participant_id", "group", SUBTYPE_COLUMN, "sex", "age", *TRAITS)


@dataclasses.dataclass(frozen=True)
class Effects:
    """Every coefficient :func:`plan` and :func:`symptom_score` apply (module docstring).

    ``*_case`` applies to a case on every day (a trait), ``*_severity`` at
    severity 1 (a state, scaled by the day's severity). The rule the values
    keep: every effect measured on a written longitudinal root lies inside its
    acceptance range on seeds 0-4 (``tests/demo/test_longitudinal.py`` measures
    them), and a change of any coefficient is checked against it.
    """

    steps_case: float = -0.26             # log steps per day
    steps_severity: float = -0.35         # log steps per day at severity 1
    steps_day_sd: float = 0.25            # lognormal day noise
    steps_weekend: float = 0.85           # weekend factor
    flatness_case: float = 0.05
    flatness_severity: float = 0.35
    flatness_max: float = 0.9
    rhr_case: float = 2.2                 # bpm
    rhr_severity: float = 5.0             # bpm at severity 1
    rhr_day_sd: float = 1.0               # bpm
    midpoint_case_min: float = 15.0
    midpoint_severity_min: float = 45.0
    midpoint_weekend_min: float = 40.0
    timing_sd_case: float = 0.10          # night noise SD x (1 + this * case + ...)
    timing_sd_severity: float = 0.5       # ... + this * s)
    waso_case_min: float = 4.0
    waso_severity_min: float = 15.0
    waso_night_sd: float = 8.0
    window_case_min: float = 4.0          # the sleep window lengthens by the added WASO: total sleep is a planted null
    window_severity_min: float = 15.0
    window_night_sd: float = 30.0
    temp_amplitude_severity: float = 0.2  # amplitude x (1 - this * s)
    scl_severity: float = 0.25            # tonic conductance x (1 - this * s)
    scl_day_sd: float = 0.1               # lognormal day noise
    score_intercept: float = 2.0
    score_case: float = 4.0
    score_severity: float = 16.0
    score_sd: float = 2.0
    score_max: int = 27

    def as_settings(self) -> dict[str, float]:
        """Every coefficient by name, for a build record."""
        return dataclasses.asdict(self)


EFFECTS: Effects = Effects()

#: Bounds a night keeps: the sleep window in minutes, and the awake gap left between two nights.
WINDOW_MIN_MINUTES: int = 240
WINDOW_MAX_MINUTES: int = 720
MIN_AWAKE_BETWEEN_NIGHTS_MIN: int = 60
#: The minutes of a night's window always left asleep, so its WASO never fills it.
MIN_ASLEEP_MINUTES: int = 120
#: Roughly how many minutes one awakening lasts: a night's awakenings are about ``waso / this``, at least one.
MINUTES_PER_AWAKENING: float = 8.0

#: An episode's course, in days (:func:`episode_severity`): the ramp either side of onset, the hold at full depth
#: (a whole number of days each root draws in this closed range), and the recovery.
EPISODE_RAMP_DAYS: int = 14
EPISODE_HOLD_DAYS: tuple[int, int] = (42, 84)
EPISODE_RECOVERY_DAYS: int = 28


def episode_severity(days: np.ndarray, *, onset: int, hold: int) -> np.ndarray:
    """One episode's severity on ``days`` (day indices), as ``float64`` rounded to 6 decimals.

    It rises linearly from 0 at ``onset - EPISODE_RAMP_DAYS`` to 1 at ``onset + EPISODE_RAMP_DAYS``, holds at 1 for
    ``hold`` days, then falls linearly to 0 over :data:`EPISODE_RECOVERY_DAYS`; 0 outside. Who has an episode, and
    when, is each root's own choice; the course is this one.
    """
    days = np.asarray(days, dtype="float64")
    rise_start = onset - EPISODE_RAMP_DAYS
    full = onset + EPISODE_RAMP_DAYS
    fall_end = full + hold + EPISODE_RECOVERY_DAYS
    rise = (days - rise_start) / (2 * EPISODE_RAMP_DAYS)
    fall = (fall_end - days) / EPISODE_RECOVERY_DAYS
    return np.round(np.clip(np.minimum(rise, fall), 0.0, 1.0), 6)


@dataclasses.dataclass(frozen=True)
class Plan:
    """A cohort's planned days and nights (:func:`plan`).

    Attributes
    ----------
    days : pandas.DataFrame
        One row per person per day, sorted by ``(participant_id, day)``.
    nights : pandas.DataFrame
        One row per night, ``n_days + 1`` per person, sorted by
        ``(participant_id, night_date)``.
    """

    days: pd.DataFrame
    nights: pd.DataFrame


DAY_COLUMNS: dict[str, str] = {
    "participant_id": "string", "day": "int64", "date": "datetime64[ns]", "severity": "float64",
    "weekend": "bool", "steps_target": "float64", "flatness": "float64", "rhr": "float64",
    "temp_mesor_c": "float64", "temp_amplitude_c": "float64", "scl_us": "float64",
}

NIGHT_COLUMNS: dict[str, str] = {
    "participant_id": "string", "night_date": "datetime64[ns]", "sleep_onset": "datetime64[ns]",
    "wake_time": "datetime64[ns]", "waso_min": "float64", "n_awakenings": "int64",
}


def person_rng(seed: int, stream: int, i: int) -> np.random.Generator:
    """Person ``i``'s generator on ``stream``: ``SeedSequence([seed, stream]).spawn(n)[i]``, for any ``n > i``.

    A spawned child's key is its position alone, so person ``i`` draws the same
    numbers whatever the cohort's size.
    """
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream)], spawn_key=(int(i),)))


def stream_rng(seed: int, stream: int) -> np.random.Generator:
    """The generator for a stream's draws that belong to no one person: ``SeedSequence([seed, stream])``."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream)]))


def on_grid(values: t.Any, decimals: int = GRID_DECIMALS) -> np.ndarray:
    """``values`` rounded to ``decimals`` (default the 1e-9 grid), as ``float64``."""
    return np.round(np.asarray(values, dtype="float64"), decimals)


def quantiles(m: int) -> np.ndarray:
    """The ``m`` standard-normal values every cell shares: ``ndtri((k + 0.5) / m)``, on the 1e-9 grid."""
    return on_grid(special.ndtri((np.arange(m, dtype="float64") + 0.5) / m))


def ages(n: int) -> np.ndarray:
    """The ``n`` ages a cohort of ``n`` people takes, youngest first, as ``int64``.

    ``AGE_MIN + AGE_SPAN * (j + 0.5) / n`` for ``j`` in ``0 .. n - 1``, on the
    1e-9 grid, rounded half up: two ages a year or more apart never round to
    one, so the ages are distinct while ``n`` is at most :data:`AGE_SPAN`, and a
    larger cohort takes every whole age from ``AGE_MIN`` to
    ``AGE_MIN + AGE_SPAN``.
    """
    grid = on_grid(AGE_MIN + AGE_SPAN * (np.arange(n, dtype="float64") + 0.5) / n)
    return np.floor(grid + 0.5).astype("int64")


def _trait_values(trait: Trait, z: np.ndarray, shift: float = 0.0) -> np.ndarray:
    if trait.kind == "lognormal":
        values = np.exp(on_grid(np.log(trait.mu) + shift) + trait.sigma * z)
    else:
        values = trait.mu + shift + trait.sigma * z
    return on_grid(np.clip(values, trait.low, trait.high), trait.decimals)


def draw_people(n: int, *, seed: int, id_format: str) -> pd.DataFrame:
    """Invent ``n`` people, ``n / 4`` in each ``(group, subtype)`` cell, their traits stratified across the cells and
    their ages dealt over them (module docstring).

    Parameters
    ----------
    n : int
        A positive multiple of 4.
    seed : int
        The root's seed.
    id_format : str
        The identifier of the *i*-th person (0-based, in the shuffled order),
        ``id_format.format(i + 1)``: ``"demo-{:03d}"``, ``"sub-demo-{:03d}"``.

    Returns
    -------
    pandas.DataFrame
        One row per person, sorted by ``participant_id``, a ``RangeIndex``
        (each row's index is the person's position, :func:`person_rng`'s
        ``i``), the columns :data:`PEOPLE_COLUMNS`. Only ``participant_id``,
        ``group``, the subtype, ``sex`` and ``age`` reach a participants file;
        the rest are latent.

    Raises
    ------
    ValueError
        ``n`` not a positive multiple of 4.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0 or n % 4:
        raise ValueError(f"the number of people must be a positive multiple of 4 (one quarter in each group and "
                         f"subtype), got {n!r}")
    n = int(n)
    m = n // 4
    rng = stream_rng(seed, PEOPLE_STREAM)
    cells = [(group, subtype) for group in GROUPS for subtype in SUBTYPES]
    order = rng.permutation(n)  # the shuffled order: person `order[j]` of the cell layout is the j-th id
    z = quantiles(m)
    # Cell c's k-th age is block k's, the block of four consecutive ages dealt by AGE_DEAL.
    blocks = ages(n).reshape(m, 4)
    cell_ages = np.array([[blocks[k, AGE_DEAL[k % 2][c]] for k in range(m)] for c in range(len(cells))],
                         dtype="int64")
    # `steps_base` depends on age, so its quantile is paired with the age's block the same way in every cell:
    # block k's age always meets the steps_pairing[k]-th quantile, and steps_base takes the same values in every
    # cell of a subtype before the age slope.
    steps_pairing = rng.permutation(m)
    n_female = int(round(FEMALE_SHARE * m))
    sexes = np.array([SEXES[0]] * n_female + [SEXES[1]] * (m - n_female), dtype=object)

    columns: dict[str, list] = {name: [] for name in PEOPLE_COLUMNS if name != "participant_id"}
    for c, (group, subtype) in enumerate(cells):
        columns["group"] += [group] * m
        columns[SUBTYPE_COLUMN] += [subtype] * m
        columns["sex"] += list(sexes[rng.permutation(m)])
        age_order = rng.permutation(m)
        age = cell_ages[c][age_order]
        columns["age"] += list(age)
        for name, trait in TRAITS.items():
            cell_z = z[steps_pairing[age_order]] if name == "steps_base" else z[rng.permutation(m)]
            values = _trait_values(trait, cell_z, SUBTYPE_SHIFTS[subtype].get(name, 0.0))
            if name == "steps_base":
                values = on_grid(values * (1.0 - STEPS_AGE_SLOPE * np.maximum(0.0, (age - 40) / 10.0)),
                                 trait.decimals)
            columns[name] += list(values)

    frame = pd.DataFrame(columns)
    ids = np.empty(n, dtype=object)
    ids[order] = [id_format.format(j + 1) for j in range(n)]
    frame.insert(0, "participant_id", ids)
    dtypes = {"participant_id": "string", "group": "string", SUBTYPE_COLUMN: "string", "sex": "string",
              "age": "int64", **{name: "float64" for name in TRAITS}}
    frame = frame.astype(dtypes).sort_values("participant_id", kind="stable").reset_index(drop=True)
    return frame[list(PEOPLE_COLUMNS)]


def is_case(people: pd.DataFrame) -> np.ndarray:
    """1.0 for each person whose group is ``case``, else 0.0, in ``people``'s order."""
    return (people["group"].astype(str).to_numpy() == "case").astype("float64")


def _weekend(dates: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(dates.dayofweek >= 5, dtype=bool)


def _check_plan_inputs(people: pd.DataFrame, start: pd.Series, n_days: int, severity: np.ndarray) -> np.ndarray:
    if n_days < 1:
        raise ValueError(f"n_days must be at least 1, got {n_days}")
    severity = np.asarray(severity, dtype="float64")
    if severity.shape != (len(people), n_days):
        raise ValueError(f"severity must have shape (people, n_days) = {(len(people), n_days)}, "
                         f"got {severity.shape}")
    if not np.isfinite(severity).all() or (severity < 0).any() or (severity > 1).any():
        raise ValueError("severity must lie in [0, 1] on every day")
    controls = ~is_case(people).astype(bool)
    if (severity[controls] != 0).any():
        raise ValueError("a control's severity must be 0 on every day: only cases have episodes")
    missing = set(people["participant_id"].astype(str)) - set(start.index.astype(str))
    if missing:
        raise ValueError(f"start has no date for {len(missing)} participant(s)")
    starts = pd.to_datetime(start.loc[people["participant_id"].astype(str).to_numpy()])
    if (starts != starts.dt.normalize()).any():
        raise ValueError("start must hold midnights")
    return severity


def plan(people: pd.DataFrame, *, start: pd.Series, n_days: int, severity: np.ndarray, seed: int,
         effects: Effects = EFFECTS) -> Plan:
    """Each person's planned days and nights over ``n_days`` from their ``start``.

    Parameters
    ----------
    people : pandas.DataFrame
        :func:`draw_people`'s frame (or rows of it, keeping their index: each
        row's index is the person's stream, :func:`person_rng`).
    start : pandas.Series
        Indexed by ``participant_id``: each person's first day, a naive midnight.
    n_days : int
        Days planned from each start.
    severity : numpy.ndarray
        ``float64``, shape ``(len(people), n_days)``, rows in ``people``'s
        order, values in [0, 1], all zero for every control.
    seed : int
        The root's seed.
    effects : Effects
        The coefficients; :data:`EFFECTS` unless a test asks otherwise.

    Returns
    -------
    Plan
        ``days``: one row per person per day (:data:`DAY_COLUMNS`). ``nights``:
        ``n_days + 1`` per person (:data:`NIGHT_COLUMNS`), the night ending on
        the morning of day 0 through the night beginning on the evening of the
        last day; ``night_date`` is the midnight of the evening a night begins
        (the wake date minus one day). Consecutive nights never overlap and
        leave at least :data:`MIN_AWAKE_BETWEEN_NIGHTS_MIN` minutes awake
        between them: a night that would is moved later, never dropped.

    Raises
    ------
    ValueError
        A severity of the wrong shape, outside [0, 1], or not zero for a
        control; a person with no start, or a start that is not a midnight.

    Notes
    -----
    Each person's draws, in this order, from :func:`person_rng` on
    :data:`PLAN_STREAM`: the day noise of steps, resting heart rate and skin
    conductance (``n_days`` standard normals each), then the night noise of
    the midpoint, the window and WASO (``n_days + 1`` each), then each night's
    awakening count (``n_days + 1`` integers in [-1, 1]).
    """
    severity = _check_plan_inputs(people, start, n_days, severity)
    e = effects
    case = is_case(people)
    day_frames: list[pd.DataFrame] = []
    night_frames: list[pd.DataFrame] = []
    days = np.arange(n_days, dtype="int64")
    for row, (index, person) in enumerate(people.iterrows()):
        pid = str(person["participant_id"])
        rng = person_rng(seed, PLAN_STREAM, int(index))
        first = pd.Timestamp(start.loc[pid])
        dates = pd.DatetimeIndex(first + pd.to_timedelta(days, unit="D"))
        s = severity[row]
        c = case[row]
        weekend = _weekend(dates)

        z_steps = rng.standard_normal(n_days)
        z_rhr = rng.standard_normal(n_days)
        z_scl = rng.standard_normal(n_days)
        log_steps = on_grid(np.log(person["steps_base"])) + e.steps_case * c + e.steps_severity * s \
            + e.steps_day_sd * z_steps
        steps = np.round(np.exp(on_grid(log_steps)) * np.where(weekend, e.steps_weekend, 1.0))
        scl = person["scl_us"] * (1.0 - e.scl_severity * s) * np.exp(on_grid(e.scl_day_sd * z_scl))
        day_frames.append(pd.DataFrame({
            "participant_id": pid,
            "day": days,
            "date": dates,
            "severity": s,
            "weekend": weekend,
            "steps_target": steps,
            "flatness": on_grid(np.minimum(e.flatness_max, e.flatness_case * c + e.flatness_severity * s), 6),
            "rhr": on_grid(person["rhr_base"] + e.rhr_case * c + e.rhr_severity * s + e.rhr_day_sd * z_rhr, 2),
            "temp_mesor_c": on_grid(np.full(n_days, person["temp_mesor_c"]), 4),
            "temp_amplitude_c": on_grid(person["temp_amplitude_c"] * (1.0 - e.temp_amplitude_severity * s), 4),
            "scl_us": on_grid(scl, 4),
        }))

        n_nights = n_days + 1
        wake_day = np.arange(n_nights)  # night j ends on the morning of day j
        s_night = s[np.minimum(wake_day, n_days - 1)]
        wake_dates = pd.DatetimeIndex(first + pd.to_timedelta(wake_day, unit="D"))
        weekend_night = _weekend(wake_dates)
        z_mid = rng.standard_normal(n_nights)
        z_window = rng.standard_normal(n_nights)
        z_waso = rng.standard_normal(n_nights)
        awakening_jitter = rng.integers(-1, 2, size=n_nights)
        timing_sd = person["timing_sd_min"] * (1.0 + e.timing_sd_case * c + e.timing_sd_severity * s_night)
        midpoint = (wake_day * MINUTES_PER_DAY + person["midpoint_min"] + e.midpoint_case_min * c
                    + e.midpoint_severity_min * s_night + e.midpoint_weekend_min * weekend_night
                    + timing_sd * z_mid)
        window = np.clip(np.round(person["tso_min"] + e.window_case_min * c + e.window_severity_min * s_night
                                  + e.window_night_sd * z_window),
                         WINDOW_MIN_MINUTES, WINDOW_MAX_MINUTES)
        onset = np.round(midpoint - window / 2.0)
        for j in range(1, n_nights):  # moved later, never dropped
            earliest = onset[j - 1] + window[j - 1] + MIN_AWAKE_BETWEEN_NIGHTS_MIN
            if onset[j] < earliest:
                onset[j] = earliest
        wake = onset + window
        waso = np.clip(np.round(person["waso_min"] + e.waso_case_min * c + e.waso_severity_min * s_night
                                + e.waso_night_sd * z_waso), 1, window - MIN_ASLEEP_MINUTES)
        n_awakenings = np.clip(np.round(waso / MINUTES_PER_AWAKENING).astype("int64") + awakening_jitter,
                               1, waso.astype("int64"))
        night_frames.append(pd.DataFrame({
            "participant_id": pid,
            "night_date": pd.DatetimeIndex(first + pd.to_timedelta(wake_day - 1, unit="D")),
            "sleep_onset": first + pd.to_timedelta(onset.astype("int64"), unit="min"),
            "wake_time": first + pd.to_timedelta(wake.astype("int64"), unit="min"),
            "waso_min": waso.astype("float64"),
            "n_awakenings": n_awakenings.astype("int64"),
        }))

    days_frame = pd.concat(day_frames, ignore_index=True).astype(DAY_COLUMNS)
    nights_frame = pd.concat(night_frames, ignore_index=True).astype(NIGHT_COLUMNS)
    days_frame = days_frame.sort_values(["participant_id", "day"], kind="stable").reset_index(drop=True)
    nights_frame = nights_frame.sort_values(["participant_id", "night_date"], kind="stable").reset_index(drop=True)
    return Plan(days=days_frame[list(DAY_COLUMNS)], nights=nights_frame[list(NIGHT_COLUMNS)])


def symptom_score(people: pd.DataFrame, severity: np.ndarray, *, seed: int, effects: Effects = EFFECTS) -> np.ndarray:
    """A synthetic questionnaire total per assessment: ``clip(round(2 + 4 case + 16 s + normal(0, 2)), 0, 27)``.

    Parameters
    ----------
    people : pandas.DataFrame
        :func:`draw_people`'s frame, or rows of it keeping their index.
    severity : numpy.ndarray
        Shape ``(len(people), k)``: a severity summary per assessment (a
        session's mean severity over its last two weeks), in [0, 1].
    seed : int
        The root's seed.

    Returns
    -------
    numpy.ndarray
        ``int64``, the shape of ``severity``. Person ``i``'s ``k`` normal draws
        come from :func:`person_rng` on :data:`SCORE_STREAM`.
    """
    severity = np.asarray(severity, dtype="float64")
    if severity.ndim != 2 or severity.shape[0] != len(people):
        raise ValueError(f"severity must have shape (people, assessments), got {severity.shape}")
    case = is_case(people)
    e = effects
    out = np.empty(severity.shape, dtype="int64")
    for row, index in enumerate(people.index):
        noise = person_rng(seed, SCORE_STREAM, int(index)).standard_normal(severity.shape[1])
        raw = e.score_intercept + e.score_case * case[row] + e.score_severity * severity[row] + e.score_sd * noise
        out[row] = np.clip(np.round(raw), 0, e.score_max).astype("int64")
    return out


__all__ = [
    "AGE_DEAL",
    "AGE_MIN",
    "AGE_SPAN",
    "DAY_COLUMNS",
    "EFFECTS",
    "EPISODE_HOLD_DAYS",
    "EPISODE_RAMP_DAYS",
    "EPISODE_RECOVERY_DAYS",
    "Effects",
    "FEMALE_SHARE",
    "GROUPS",
    "SUBTYPE_SHIFTS",
    "NIGHT_COLUMNS",
    "PEOPLE_COLUMNS",
    "PEOPLE_STREAM",
    "PLAN_STREAM",
    "Plan",
    "SCORE_STREAM",
    "SEXES",
    "SUBTYPES",
    "SUBTYPE_COLUMN",
    "SUBTYPE_WORDS",
    "TRAITS",
    "Trait",
    "ages",
    "draw_people",
    "episode_severity",
    "is_case",
    "on_grid",
    "person_rng",
    "plan",
    "quantiles",
    "stream_rng",
    "symptom_score",
]
