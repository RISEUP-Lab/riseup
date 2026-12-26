"""Public entry points: ``extract_epochs()``, ``extract_canonical_tables()``,
``extract_classical_features()``.

``extract_epochs()`` and ``extract_classical_features()`` are the contract for
callers; ``extract_canonical_tables()`` is for building a store, and the
raw-sensor runners call it. Internal modules (``calibration.py``, ``staging.py``,
``windowing/classical.py``, etc.) are implementation detail behind all three. **Nothing here writes**: every function returns DataFrames, and
persisting them is ``io/canonical.py``'s job, driven batch by batch by
``io/batch_run.py`` from a runner. ``extract_epochs()`` -- and so
``extract_canonical_tables()`` -- does *read*, through the dataset's ``fetch()``;
``extract_classical_features()`` takes an epoch table already in memory.

``extract_canonical_tables()`` is the per-participant assembly every raw-sensor
runner performs (epochs, then ``intervals`` and ``daily`` built from them, then an
optional coarser epoch table), and ``extract_subject_features()`` is the sweep with
the raw-accelerometer rules stated once in :data:`ACCELEROMETER_SWEEP_RULES`.

**Scope**: three ``sensors/`` pipelines -- ``accelerometer`` (raw tri-axial
signal: Axivity, E4 and EmbracePlus), and ``eda`` and ``bvp`` (E4 and EmbracePlus). Select them
with ``sensors=``; ``ecg`` is the one remaining declared placeholder and raises
``NotImplementedError``.

``accelerometer`` is mandatory and cannot be omitted: it produces the epoch
grid, ``wear_flag`` and ``sleep_stage``, and the other modalities -- each read
at its **own native rate** off its own frame -- are epoched onto the same
calendar-aligned bins and left-joined onto the epochs it emitted.

Vendor / pre-epoched datasets do not pass through here at all: they have no raw
signal and therefore no pipeline, and reach the canonical tables through their
own adapter instead.

``extract_epochs()`` also returns ``nightly``/``minute_sleep`` --
``sleep_window.py``'s own internal, non-canonical HDCZA output -- alongside
the canonical epoch table. Not part of ``schema.py``, but carried through so
``extract_classical_features()`` can build the canonical ``sleep_episodes``
table from skdh's own per-night endpoints (``sensors/accelerometer/sleep_episodes.py``) without
re-running HDCZA a second time on the same raw signal.

It also returns ``provenance``, recording what the resampling step did --
see ``resampling.py`` for why that step exists and why its effect is
reported rather than left implicit.
"""

import importlib
import inspect
import warnings
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd
from skdh.preprocessing import AccelThresholdWearDetection

from riseup.preprocessing import qc, rawsignal, schema, timebase
from riseup.preprocessing.provenance import ParticipantRefused
from riseup.preprocessing.sensors import checks
from riseup.preprocessing.sensors.accelerometer import (
    axis_checks,
    calibration,
    epoching,
    nonwear,
    resampling,
    sleep_window,
    staging,
)
from riseup.preprocessing.sensors.accelerometer import sleep_episodes as features_sleep
from riseup.preprocessing.tables import daily as daily_table
from riseup.preprocessing.tables import epochs as epoch_table
from riseup.preprocessing.windowing.classical import (
    DEFAULT_MIN_POPULATED_PROFILE_BINS,
    DEFAULT_MIN_VALID_DAYS_PER_WINDOW,
    DEFAULT_MIN_VALID_HOURS_PER_DAY,
    DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
    sweep_windows,
)

#: The modalities ``extract_epochs`` can run. ``accelerometer`` is mandatory and
#: always first -- it owns the epoch grid, ``wear_flag`` and ``sleep_stage``, and
#: the others are left-joined onto the epochs it produces (see
#: ``rawsignal``'s multi-rate contract). ``ecg`` is the one declared placeholder
#: and still raises; there is no ``temp`` modality (the accelerometer pipeline
#: epochs temperature).
_SUPPORTED_SENSORS = (
    rawsignal.MODALITY_ACCELEROMETER,
    rawsignal.MODALITY_EDA,
    rawsignal.MODALITY_BVP,
)

#: ``resample_hz`` sentinel: take each session's grid rate from the adapter's
#: own ``sampling_frequency_by_session`` metadata (the rate the adapter
#: declares for that deployment -- read from its file, or derived from it as
#: the EmbracePlus adapter does) rather than requiring the caller to restate
#: it. Per session, because one person's deployments may be configured
#: at different rates.
RESAMPLE_NOMINAL = "nominal"

#: Plausible range, in degrees Celsius, for a temperature channel that reads
#: the device's own case (``temperature_kind="device"``: the Axivity's, the
#: one the autocalibration models) -- wide enough to span a worn device and one
#: left in a cold or warm room, narrow enough that a sensor fault or a
#: mis-scaled channel falls outside. Three readers: ``temp_avg`` on a device
#: whose adapter declares ``"device"`` or nothing; the raw-signal QC's
#: ``frac_temperature_out_of_range`` on every device, a fault indicator that
#: must not count a band off the wrist as a fault; and the epoch temperature
#: the wear cross-check (``_wear_temperature_counts``) reads.
#: Not a cited external standard; neither skdh nor GGIR documents one, and
#: getting this wrong in the other direction is exactly what produced the
#: DETACH/GENEActiv temperature-threshold problem this pipeline already hit.
DEFAULT_TEMPERATURE_RANGE_C = (10.0, 45.0)

#: Plausible range, in degrees Celsius, for ``temp_avg`` from a channel that
#: reads the skin under a wristband (``temperature_kind="skin"``: the E4's and
#: the EmbracePlus's). On the E4 it follows the range of valid values in
#: Böttcher et al. (2022)'s signal quality assessment (Sci Rep 12:21412,
#: doi:10.1038/s41598-022-25949-x); taking it for the EmbracePlus, the same
#: kind of sensor, is RISE UP's own choice. Off the wrist such a sensor reads
#: the room, mostly below 25 degC, so ``temp_avg`` is then missing rather than
#: the room's temperature. Not to be confused with ``skin_temperature_range_c``,
#: the narrower band of the quality record's wear cross-check, which changes
#: no table.
SKIN_TEMPERATURE_RANGE_C = (25.0, 40.0)

#: ``temp_avg``'s plausible range for each kind of temperature channel an
#: adapter declares in ``metadata["temperature_kind"]``
#: (``calibration.TEMPERATURE_KINDS``): device knowledge, the same declaration
#: the calibration keys on. An adapter that declares nothing gets
#: :data:`DEFAULT_TEMPERATURE_RANGE_C`, as its calibration keeps the channel.
TEMPERATURE_RANGE_C_BY_KIND = MappingProxyType({
    "device": DEFAULT_TEMPERATURE_RANGE_C,
    "skin": SKIN_TEMPERATURE_RANGE_C,
})


def _temperature_range_for(temperature_kind: str | None) -> tuple[float, float]:
    """``temp_avg``'s plausible range for a channel of ``temperature_kind`` (``None``: undeclared)."""
    if temperature_kind is None:
        return DEFAULT_TEMPERATURE_RANGE_C
    if temperature_kind not in TEMPERATURE_RANGE_C_BY_KIND:
        raise ValueError(
            f"temperature_kind must be one of {tuple(TEMPERATURE_RANGE_C_BY_KIND)} or None, "
            f"got {temperature_kind!r}"
        )
    return TEMPERATURE_RANGE_C_BY_KIND[temperature_kind]


def temperature_settings(temperature_kind: str | None) -> dict:
    """The temperature settings a build uses for a device whose channel is ``temperature_kind``, as a build records them.

    The defaults :func:`extract_canonical_tables` resolves when given none, which is how every command calls it:

    - ``temp_avg_range_c``: ``temp_avg``'s plausible range, resolved from the kind
      (:data:`TEMPERATURE_RANGE_C_BY_KIND`; :data:`DEFAULT_TEMPERATURE_RANGE_C` for ``None``);
    - ``min_temperature_coverage``: the share of an epoch's samples that must lie in that range for ``temp_avg``
      to be kept (``epoching.DEFAULT_MIN_TEMPERATURE_COVERAGE``);
    - ``raw_signal_temperature_range_c``: the range of the raw-signal check's ``frac_temperature_out_of_range``,
      :data:`DEFAULT_TEMPERATURE_RANGE_C` on every device (a fault indicator, not a plausibility rule).

    Ranges are lists, as JSON holds them.

    Raises
    ------
    ValueError
        If ``temperature_kind`` is neither ``None`` nor a key of :data:`TEMPERATURE_RANGE_C_BY_KIND`.

    Examples
    --------
    >>> temperature_settings("skin")
    {'temp_avg_range_c': [25.0, 40.0], 'min_temperature_coverage': 0.5, 'raw_signal_temperature_range_c': [10.0, 45.0]}
    """
    return {
        "temp_avg_range_c": list(_temperature_range_for(temperature_kind)),
        "min_temperature_coverage": epoching.DEFAULT_MIN_TEMPERATURE_COVERAGE,
        "raw_signal_temperature_range_c": list(DEFAULT_TEMPERATURE_RANGE_C),
    }


def _read_subject(
    data_root, subject_id: str, *, dataset: str, fetch_kwargs: dict | None = None
):
    """Read one subject's raw signal table through that dataset's adapter.

    The dataset registry is resolved lazily so that importing this module does
    not pull in any cohort's optional dependencies.

    Returns
    -------
    tuple of (pd.DataFrame or dict of {str: pd.DataFrame}, dict)
        The raw signal table(s) and their metadata, **exactly as**
        ``datasets/<name>/adapt.adapt_subject`` returns them -- either a single
        frame (a single-clock device, Axivity included) or a mapping keyed by
        modality (``rawsignal``'s multi-rate contract). A subject recorded
        across several sessions arrives here already concatenated and
        time-sorted, each row keeping its ``session_id``.

        Normalising the two shapes into one is :func:`_as_modality_frames`'
        job, deliberately *not* done here: this function is the seam tests
        monkeypatch to inject a raw table without touching disk, so it must
        return what an adapter returns and nothing more.

    Notes
    -----
    ``fetch_kwargs`` is forwarded verbatim to that adapter's
    ``fetch_subject``. The registry fixes the *positional* contract
    (``data_root``, ``subject_id``) and nothing else, so a cohort whose
    ``fetch`` takes selection arguments -- E4's study-exclusion and
    minimum-duration gates -- is driven through this entry point under the
    same gates it was listed under, never under the adapter's defaults.
    """
    from riseup.preprocessing import datasets

    adapter = datasets.get_adapter(dataset)
    sessions = adapter.fetch.fetch_subject(data_root, subject_id, **(fetch_kwargs or {}))
    return adapter.adapt.adapt_subject(sessions)


def _as_modality_frames(raw, *, dataset: str) -> dict[str, pd.DataFrame]:
    """Normalise an adapter's raw-signal output to ``{modality: frame}``.

    Both adapter shapes are first-class (``rawsignal``'s multi-rate contract):
    a single frame is the right answer whenever every consumed channel shares
    one clock, and a mapping is required as soon as one does not. Collapsing
    them here means the pipeline below has one shape to reason about, and no
    adapter has to grow a dict for the sake of uniformity.
    """
    if isinstance(raw, pd.DataFrame):
        return {rawsignal.MODALITY_ACCELEROMETER: raw}
    if not isinstance(raw, dict):
        raise TypeError(
            f"the {dataset!r} adapter's adapt_subject returned {type(raw).__name__}; the raw "
            "signal contract is a DataFrame (one clock) or a dict keyed by modality "
            "(see rawsignal.py)"
        )
    if rawsignal.MODALITY_ACCELEROMETER not in raw:
        raise ValueError(
            f"the {dataset!r} adapter returned no {rawsignal.MODALITY_ACCELEROMETER!r} frame "
            f"(got {sorted(raw)}). It is mandatory: it owns the epoch grid, wear_flag and "
            "sleep_stage, and every other modality is joined onto the epochs it produces."
        )
    return raw


#: The parameters of :func:`extract_epochs` that are not settings of its steps:
#: what to read, and the identity written on every row.
_NOT_EPOCH_SETTINGS: tuple[str, ...] = (
    "data_root", "subject_id", "participant_id", "dataset", "fetch_kwargs", "source",
)

#: The arguments of ``calibration.calibrate`` that :func:`extract_epochs` gives
#: it itself, so ``calibration_kwargs`` may not hold them.
_CALIBRATION_SET_HERE: tuple[str, ...] = ("time", "accel", "temperature", "fs")

#: The arguments of each other modality's ``epoch_session`` that
#: :func:`extract_epochs` gives it itself, so its ``*_kwargs`` may not hold
#: them: the session's samples, the epoch length, the label of its messages,
#: and (the pulse's) the sleep windows the accelerometer found.
_MODALITY_SET_HERE: MappingProxyType = MappingProxyType({
    rawsignal.MODALITY_EDA: ("chunk", "epoch_length_s", "label"),
    rawsignal.MODALITY_BVP: ("chunk", "epoch_length_s", "label", "sleep_windows"),
})


def _resolve_sensors(sensor: str | None, sensors) -> tuple[str, ...]:
    """The pipelines to run, accelerometer first; refused as :func:`extract_epochs`' Raises says."""
    if sensor is not None and sensors is not None:
        raise ValueError(
            f"pass either sensor= (scalar) or sensors= (tuple), not both; got "
            f"sensor={sensor!r} and sensors={sensors!r}"
        )
    if sensors is None:
        sensors = (rawsignal.MODALITY_ACCELEROMETER,) if sensor is None else (sensor,)
    sensors = tuple(sensors)

    unknown = [s for s in sensors if s not in _SUPPORTED_SENSORS]
    if unknown:
        raise NotImplementedError(
            f"extract_epochs implements {list(_SUPPORTED_SENSORS)}, got {unknown} "
            "(the remaining sensors/ modalities are declared placeholders; data a device summarised itself has no "
            "pipeline at all and reaches the canonical tables via its own adapter)"
        )
    if rawsignal.MODALITY_ACCELEROMETER not in sensors:
        raise ValueError(
            f"sensors={sensors!r} omits {rawsignal.MODALITY_ACCELEROMETER!r}, which is "
            "mandatory: it produces the epoch grid, wear_flag and sleep_stage that every "
            "other modality is joined onto"
        )
    if len(set(sensors)) != len(sensors):
        raise ValueError(f"sensors={sensors!r} repeats a modality")
    # Deterministic order, accelerometer first, so the join order below cannot
    # depend on how the caller happened to spell the tuple.
    return tuple(s for s in _SUPPORTED_SENSORS if s in sensors)


def _check_resample_hz(resample_hz) -> None:
    """Refuse a ``resample_hz`` that is not ``"nominal"``, ``None`` or a finite number above 0."""
    if resample_hz is None or resample_hz == RESAMPLE_NOMINAL:
        return
    if isinstance(resample_hz, str):
        raise ValueError(
            f"resample_hz must be {RESAMPLE_NOMINAL!r}, None or a rate in Hz above 0, got {resample_hz!r}"
        )
    checks.check_number("resample_hz", resample_hz, above=0)


def _check_modality_settings(modality: str, kwargs, *, epoch_length_s) -> None:
    """Refuse a setting of one other modality's ``epoch_session``, by that module's ``check_settings``.

    The module is imported here, as :func:`_join_modality` imports it, so that
    checking costs a caller of the accelerometer alone nothing.
    """
    name = f"{modality}_kwargs"
    settings = dict(kwargs) if isinstance(kwargs, dict) else kwargs
    if modality == rawsignal.MODALITY_BVP and isinstance(settings, dict):
        # Read by _process_session, never passed on (extract_epochs' bvp_kwargs).
        checks.check_flag("compute_prv", settings.pop("compute_prv", True))
    module = importlib.import_module(_MODALITY_MODULES[modality])
    checks.check_keywords(name, settings, module.epoch_session, reserved=_MODALITY_SET_HERE[modality])
    module.check_settings(epoch_length_s=epoch_length_s, **(settings or {}))


def check_epoch_settings(**settings) -> None:
    """Refuse a setting :func:`extract_epochs` would refuse or mishandle, before any file is read.

    Takes :func:`extract_epochs`' settings by name, every parameter but what to
    read and the identity written on the rows (``data_root``, ``subject_id``,
    ``participant_id``, ``dataset``, ``fetch_kwargs``, ``source``); a setting
    not given takes :func:`extract_epochs`' default. :func:`extract_epochs`
    calls it first, with every setting, and a command calls it on the values
    of its options before it starts (``riseup.run._entry.refuse_unbuildable``).

    Each step's own check is called with the settings :func:`extract_epochs`
    will pass it, so a setting is refused here exactly as the step would refuse
    it: ``resampling.check_settings`` (by ``resample_hz``'s own rule:
    ``"nominal"``, ``None`` or a rate above 0), ``calibration.check_settings``
    (``fs`` and ``calibration_kwargs``), ``nonwear.check_settings``
    (``wear_method``, ``wear_kwargs``, ``fill_values``),
    ``epoching.check_settings`` (``epoch_length_s``, ``metrics``,
    ``temperature_range_c`` when given, ``min_temperature_coverage``),
    ``sleep_window.check_settings`` (``day_window``, ``sleep_kwargs``) and,
    only for the sensors ``sensors`` asks for, ``sensors.eda.check_settings``
    on ``eda_kwargs`` and ``sensors.bvp.check_settings`` on ``bvp_kwargs``.
    The quality checks' own bounds, ``accel_magnitude_max_g`` (a number above
    0) and ``skin_temperature_range_c`` (two finite temperatures, the lower
    below the upper), are checked by the rules every sensor shares
    (``sensors.checks``).

    The checks that need the data wait for it: a session's nominal sampling
    rate (the rate the device was set to record at, which its adapter gives) or
    the rate read from its times, and the rules on it (a skin
    conductance ``max_gap_s`` of at least one sampling interval once
    stretched by ``timebase.GAP_TOLERANCE_MARGIN``, among them), are checked
    once the session is read, before it is processed.

    Raises
    ------
    TypeError
        If a name is not a setting of :func:`extract_epochs`; if a number is
        not a number, a flag not ``True`` or ``False``, or a range not a
        sequence; if ``calibration_kwargs``, ``wear_kwargs``,
        ``sleep_kwargs``, ``eda_kwargs`` or ``bvp_kwargs`` is not a dict, or
        holds a name its step does not take or one :func:`extract_epochs`
        sets itself.
    ValueError
        If a setting's value is not one its step accepts (each step's
        ``check_settings`` says which); if ``sensors`` leaves out
        ``"accelerometer"`` or repeats a name, or is given with ``sensor``.
    NotImplementedError
        If ``sensors`` names a sensor other than ``"accelerometer"``,
        ``"eda"`` and ``"bvp"``.
    ImportError
        If ``eda_kwargs`` names a ``phasic_method`` whose package is not
        installed.
    """
    parameters = inspect.signature(extract_epochs).parameters
    names = [name for name in parameters if name not in _NOT_EPOCH_SETTINGS]
    unknown = sorted(set(settings) - set(names))
    if unknown:
        raise TypeError(f"{unknown} is not a setting of extract_epochs; its settings are {names}")
    given = {name: settings.get(name, parameters[name].default) for name in names}

    sensors = _resolve_sensors(given["sensor"], given["sensors"])
    fs = given["fs"]
    _check_resample_hz(given["resample_hz"])
    calibration_kwargs = given["calibration_kwargs"]
    checks.check_keywords(
        "calibration_kwargs", calibration_kwargs, calibration.calibrate, reserved=_CALIBRATION_SET_HERE
    )
    calibration.check_settings(fs=fs, **(calibration_kwargs or {}))
    nonwear.check_settings(
        fs=fs, method=given["wear_method"], wear_kwargs=given["wear_kwargs"], fill_values=given["fill_values"]
    )
    epoching.check_settings(
        epoch_length_s=given["epoch_length_s"],
        metrics=given["metrics"],
        temperature_range_c=given["temperature_range_c"],
        min_temperature_coverage=given["min_temperature_coverage"],
    )
    sleep_window.check_settings(fs=fs, day_window=given["day_window"], sleep_kwargs=given["sleep_kwargs"])
    if given["accel_magnitude_max_g"] is not None:
        checks.check_number("accel_magnitude_max_g", given["accel_magnitude_max_g"], above=0)
    if given["skin_temperature_range_c"] is not None:
        checks.check_ordered_pair("skin_temperature_range_c", given["skin_temperature_range_c"], unit="°C")
    for modality in sensors:
        if modality != rawsignal.MODALITY_ACCELEROMETER:
            _check_modality_settings(
                modality, given[f"{modality}_kwargs"], epoch_length_s=given["epoch_length_s"]
            )


def extract_epochs(
    data_root,
    subject_id: str,
    *,
    participant_id: str,
    dataset: str,
    fetch_kwargs: dict | None = None,
    source: str | None = None,
    sensor: str | None = None,
    sensors: tuple[str, ...] | None = None,
    eda_kwargs: dict | None = None,
    bvp_kwargs: dict | None = None,
    epoch_length_s: int = 60,
    metrics: str | tuple[str, ...] = ("enmo", "mad"),
    fs: float | None = None,
    resample_hz: float | str | None = RESAMPLE_NOMINAL,
    calibration_kwargs: dict | None = None,
    wear_method: str = "accel_threshold",
    wear_kwargs: dict | None = None,
    fill_values: dict | None = None,
    day_window: tuple[int, int] = (12, 24),
    sleep_kwargs: dict | None = None,
    accel_magnitude_max_g: float | None = None,
    temperature_range_c: tuple[float, float] | None = None,
    min_temperature_coverage: float = epoching.DEFAULT_MIN_TEMPERATURE_COVERAGE,
    skin_temperature_range_c: tuple[float, float] | None = None,
) -> dict:
    """Raw tri-axial signal -> canonical epoch-level table, one subject at a time.

    Orchestrates the accelerometer route end to end: the dataset's
    ``fetch()`` -> ``adapt()`` -> ``calibration.py`` -> ``nonwear.py`` ->
    ``epoching.py`` -> ``sleep_window.py`` -> ``staging.py``, then the
    canonical conformance gate.

    Nothing needs casting or staging first: the dataset's own files are read
    where they are.

    Parameters
    ----------
    data_root : Path
        Dataset root, e.g. ``data/my_study`` -- never hardcoded.
    subject_id : str
        e.g. ``"sub-001"``.
    participant_id : str
        Attached to every output row -- caller decides the ``subject_id`` ->
        ``participant_id`` mapping. On the Axivity pathway the two are the same string
        (``"sub-001"``); a cohort whose sourcedata is keyed by session resolves
        it from the study's own ``participants`` file, in ``fetch``.
    source : str, optional
        Provenance string stamped on every output row, e.g. ``"mystudy_AX6"``.
        ``None`` (default) takes the adapter's own ``metadata["source"]`` --
        the dataset knows its study acronym and device model, and a caller
        restating them is a caller who can get them wrong. Pass a string only
        to deliberately override that. A ``None`` here *and* an adapter that
        reports none raises: ``source`` is non-nullable on every canonical
        table (``schema.py``), so an unknown provenance must surface as an
        error rather than as a plausible-looking placeholder.
    dataset : str
        Which dataset adapter to drive, e.g. ``"axivity"`` -- one of
        ``datasets.DATASET_ADAPTERS``, resolved lazily. Required rather than
        defaulted: silently running the Axivity adapter against a root in
        another format is exactly the kind of mistake a default invites.
    fetch_kwargs : dict, optional
        Extra keyword arguments for that dataset's ``fetch_subject``. The
        registry fixes only the positional contract, so a cohort whose
        ``fetch`` takes selection arguments -- E4's per-session study-exclusion
        and minimum-duration gates, for instance -- passes them here rather
        than needing a special case. ``None`` (default) uses the adapter's own
        defaults.
    sensor : str, optional
        Scalar alias for ``sensors`` -- ``sensor="accelerometer"`` and
        ``sensors=("accelerometer",)`` mean the same thing. Kept because it is
        what every existing caller passes. Passing **both** raises rather than
        picking one.
    sensors : tuple of str, optional
        Which ``sensors/`` pipelines to run, from
        ``("accelerometer", "eda", "bvp")``. Default ``("accelerometer",)``.
        ``"ecg"`` is the one remaining declared placeholder and raises
        ``NotImplementedError``. There is no ``"temp"`` modality: temperature is
        epoched by the accelerometer pipeline into ``temp_avg``. Vendor /
        pre-epoched data is deliberately **not** a value here -- it has no raw
        signal and no pipeline, and reaches the canonical tables through its
        own adapter.

        ``"accelerometer"`` is **mandatory** and cannot be omitted: it produces
        the epoch grid, ``wear_flag`` and ``sleep_stage``, and the other
        modalities are left-joined onto the epochs it emits. A modality one
        session lacks while others carry it leaves that session's channels
        null, and its QC says the session held no sample of it, and why: its
        file is missing, its file or stream held no sample, or no block was
        long enough to keep (``modalities[<sensor>]["skipped"]``). A modality no session holds a
        sample of is the same in every session: the participant is built
        without it, its channels null on every row, with a warning naming the
        participant and the signal. A modality the dataset's adapter has no
        stream for at all (``"eda"`` on an Axivity) is a caller error, and
        refused (see Raises).
    eda_kwargs : dict, optional
        Forwarded to ``sensors/eda``'s per-session entry point: the Kleckner
        thresholds (``eda_range_us``, ``max_slew_us_per_s``,
        ``temperature_range_c``, ``dilation_s``), ``min_segment_s``,
        ``scr_amplitude_min_us`` and ``min_eda_coverage``. Only read when
        ``"eda"`` is in ``sensors``.
    bvp_kwargs : dict, optional
        Forwarded to ``sensors/bvp``'s per-session entry point:
        ``hr_range_bpm``, ``compute_quality``, ``prv_kwargs`` and the NeuroKit
        method names. Only read when ``"bvp"`` is in ``sensors``.

        One key is consumed here rather than forwarded: ``compute_prv``
        (default ``True``) decides whether the detected sleep windows are
        handed to BVP for the nocturnal PRV summary. It is popped, so
        ``sensors/bvp`` never sees it. ``prv_kwargs`` itself passes through
        untouched -- see ``sensors.bvp.epoch_session``.
    epoch_length_s : int, optional
        Passed to ``epoching.epoch_raw_signal`` -- must be one of
        ``schema.ALLOWED_RAW_ACC_EPOCH_LENGTHS_S``, ``(1, 5, 10, 15, 30, 60)``.
        Default 60. A session too short to fill one epoch is set aside (see
        Notes).
    metrics : str or tuple of str, optional
        Passed to ``epoching.epoch_raw_signal``. Default both ``enmo``/``mad``.
    fs : float, optional
        Sampling frequency in Hz, shared across calibration/nonwear/sleep
        detection. If not provided, it is taken from the resampling grid
        (exact, since the signal was just placed on it); with resampling
        disabled and no ``fs`` given, each ``skdh`` stage falls back to
        inferring it from ``time``.
    resample_hz : float, str or None, optional
        Grid frequency for ``resampling.py``'s re-grid onto a true uniform
        clock, applied between reading and calibration. ``"nominal"``
        (default) re-grids **each session at its own** nominal rate, from the
        adapter's ``sampling_frequency_by_session``; a float applies that one
        rate to every session; ``None`` disables resampling entirely and
        passes the recorded, non-uniform axis straight through.

        On by default because ``skdh``'s algorithms index by sample
        position and assume a uniform axis -- see ``resampling.py``'s
        docstring for the full justification. Disabling it is a legitimate
        choice for inspecting the recorded signal untouched, but leaves
        every ``skdh`` window length slightly off its nominal duration.
    calibration_kwargs : dict, optional
        Passed through to ``calibration.calibrate`` (e.g. ``min_hours``,
        ``apply``, ``gravity_band_g``: the still windows the fit is given,
        ``max_gain_difference``: the gains a fit may have,
        ``apply_fit_above_target``: whether a last fit that did not meet the
        target is applied; the last three are recorded per session as
        ``qc["calibration_gravity_band_g"]``,
        ``qc["calibration_max_gain_difference"]`` and
        ``qc["calibration_apply_fit_above_target"]``).
    wear_method : {"accel_threshold", "detach"}, optional
        Passed to ``nonwear.process``. Default ``"accel_threshold"``.
    wear_kwargs, fill_values : dict, optional
        Passed through to ``nonwear.process``.
    day_window : tuple of int, optional
        Passed to ``sleep_window.detect_sleep``. Default ``(12, 24)``.
    sleep_kwargs : dict, optional
        Passed through to ``sleep_window.detect_sleep``.
    accel_magnitude_max_g : float or None, optional
        Upper plausibility bound, in g, for ``|a|``. ``None`` (default)
        derives it from the subject's own declared per-axis dynamic range
        in the adapter's metadata (``accel_range_g``), as
        ``sqrt(3) * accel_range_g``
        -- the largest magnitude that range can physically produce, with
        all three axes at the rail simultaneously. ``None`` *and* no
        declared range means the check is reported as not run rather than
        run with a guessed bound. See :func:`_raw_signal_qc` for why the
        per-axis saturation fraction, not this bound, is the clipping
        signal.
    min_temperature_coverage : float, optional
        Fraction of an epoch's samples that must carry a plausible temperature
        reading before ``temp_avg`` is reported for it; below it the epoch's
        mean is null. Default
        ``epoching.DEFAULT_MIN_TEMPERATURE_COVERAGE`` -- see that constant for
        why the denominator is *samples present* rather than *samples
        expected*, and for the one failure mode it catches that ``wear_flag``
        does not. Ignored for a device that records no temperature.
    temperature_range_c : tuple of float, optional
        ``(lower, upper)`` plausibility bounds in degrees Celsius for the
        samples ``temp_avg`` averages. ``None`` (default) takes the range for
        what the adapter declares its channel measures
        (:data:`TEMPERATURE_RANGE_C_BY_KIND`): :data:`SKIN_TEMPERATURE_RANGE_C`
        for skin, :data:`DEFAULT_TEMPERATURE_RANGE_C` for the device's own case
        or an undeclared channel. A value given wins. The raw-signal QC's count
        of implausible temperatures and the wear cross-check always use
        :data:`DEFAULT_TEMPERATURE_RANGE_C`. Ignored for a device that records
        no temperature.
    skin_temperature_range_c : tuple of float, optional
        ``(lower, upper)`` band, in degrees Celsius, within which the device's
        temperature channel reads a **worn wrist** -- Kleckner 2018's rule 3
        band, ``(30, 40)``, for a device whose channel is skin temperature.
        ``None`` (default) means the check is **not run** and its counts are
        reported as ``None``.

        Opt-in rather than defaulted because ``temp_avg`` carries two physical
        quantities: on an Axivity or GENEActiv it is the
        device's own temperature, typically low twenties degC when worn, and a skin band
        would call every worn epoch cold. Only a caller that knows its channel
        is skin temperature (the E4) should pass one.

        When it runs, ``provenance["qc"]`` gains per-epoch **counts**
        cross-tabulating ``wear_flag`` against the band --
        ``n_epochs_nonwear_warm`` (the accelerometer said off, the skin said
        on) and ``n_epochs_worn_cold`` (the reverse), beside their
        denominators -- so the accelerometer's verdict can be checked against
        the only independent evidence the recording carries. Counts rather
        than fractions so they sum across sessions. Nothing is changed by it:
        ``wear_flag`` stays what the accelerometer said.

    Returns
    -------
    dict
        ``"epochs"``: the canonical epoch-level table (``schema.py``'s
        ``EPOCH_COLUMNS``/``EPOCH_DTYPES``), ``sleep_stage`` populated. ``"nightly"``, ``"minute_sleep"``: ``sleep_window.py``'s
        own non-canonical HDCZA output for the same subject, carried through
        so :func:`extract_classical_features` can build ``sleep_episodes``
        without re-running HDCZA. ``"provenance"``: a dict with
        ``time_axis`` (the adapter's own declaration), ``fs`` (the rate
        actually handed to the ``skdh`` stages, or ``None`` when the sessions
        ran at different rates -- ``sessions[i]["fs"]`` holds each one),
        ``timezone`` (the
        recording's declared IANA zone, or ``None``) and ``single_timezone_assumed``
        (``False`` only where the adapter's sessions declare different zones,
        and ``timezone`` is then ``None``, so the DST check cannot run; a zone
        change within one recording is not modelled, see ``timebase.py``),
        ``resampling``
        (``resampling.resample_to_uniform``'s provenance, or ``None`` when
        the step was skipped), ``adapter_sessions`` (the dataset adapter's own
        per-session sidecars, for adapters that compute provenance recoverable
        from nowhere else -- E4's reconstructed axis and temperature hold) and
        ``qc`` (``qc.py``'s plausibility results
        for this subject -- see :func:`_raw_signal_qc`). None of the QC
        results gate the pipeline: a flagged recording still produces a full
        epoch table. Surfacing is the point; deciding what to exclude is the
        consumer's call, the same posture GGIR takes with ``cleaningcode``.

    Raises
    ------
    TypeError, ValueError, NotImplementedError, ImportError
        Before any file is read, for every setting a step would refuse
        whatever the recording: each step's own check is called first with
        the settings this function will pass it, the defaults resolved, and
        those of ``eda_kwargs`` and ``bvp_kwargs`` only when ``sensors`` asks
        for that sensor (:func:`check_epoch_settings`, whose Raises lists
        them). Among them a ``resample_hz`` other than ``"nominal"``, ``None``
        or a rate above 0, and a ``sensors`` without ``"accelerometer"`` or
        naming a sensor whose pipeline is not built.
    ValueError
        Once the participant's files are read: if no ``source`` is given and
        the adapter reports none; if ``dataset`` is unknown; if
        ``resample_hz="nominal"`` but the adapter declares no nominal rate
        for a session (``sampling_frequency_by_session``); or if a rule that
        needs a session's sampling rate refuses it (a skin conductance
        ``max_gap_s`` below one sampling interval once stretched by
        ``timebase.GAP_TOLERANCE_MARGIN``, for one).
    ParticipantRefused
        If every session of the subject is set aside (see Notes): each too
        short to fill one epoch, under any wear method; without a temperature,
        under ``wear_method="detach"``; shorter than the wear method's window,
        under either; or a mix of these, each session then named with its
        cause. Or if ``sensors`` names a signal the dataset's
        adapter has no stream for (``"eda"`` on an Axivity). The message does
        not name the subject, which the caller holds. A signal the adapter has a stream for
        but no session holds a sample of (an E4 whose ``EDA.csv`` is empty or
        missing in every session) is not refused: see ``sensors``.
    schema.SchemaError
        If the epoch table this pipeline produced does not conform to the
        canonical schema -- checked before returning, always.

    Notes
    -----
    **Temperature is optional.** A tri-axial recording with no temperature
    channel runs the full pipeline; only three things change, all of them
    reported rather than silent:

    - **Calibration** drops its temperature-dependent term. ``skdh``'s
      ``CalibrateAccelerometer`` applies ``(accel + offset) * scale`` instead
      of ``(accel + offset) * scale + (temperature - temp_mean) * temp_scale``,
      and ``temperature_scale`` comes back meaningless. Recorded as
      ``qc["calibration_temperature_term"]`` (``False``) beside
      ``qc["has_temperature"]``. The same happens on a device that records
      *skin* temperature, which its adapter declares
      (``metadata["temperature_kind"] = "skin"``, E4 and EmbracePlus): the
      term models the sensor's own temperature (van Hees et al. 2014), so the
      channel is kept for everything else but not given to the calibration.
    - **``wear_method="detach"`` is unavailable** -- it is a temperature
      algorithm. A session without temperature is **set aside** under it: not
      processed, named in a warning and in ``qc["sessions_set_aside"]`` with
      the cause, while the subject's other sessions are processed; a subject
      with no session left is refused (``ParticipantRefused``). The default
      ``"accel_threshold"`` (skdh's SD and range rule) reads movement alone
      and is device-agnostic.
    - **The temperature plausibility check does not run**, and reports
      ``None`` rather than a clean ``0.0``; so do the session's other
      temperature entries (:data:`_TEMPERATURE_QC_FIELDS`).

    **A session too short to fill one epoch is set aside, on every wear
    method.** A session whose samples cover less than ``epoch_length_s`` (their
    number times the mean interval between them, :func:`_shorter_than_one_epoch`)
    is set aside before any session is processed, as DETACH's are: named in a
    warning and in ``qc["sessions_set_aside"]`` with the cause
    (:data:`SHORTER_THAN_ONE_EPOCH`), while the subject's other sessions are
    processed; a subject with no session left is refused
    (``ParticipantRefused``). No step below could make a row from it: the
    re-grid needs two samples, and each wear method judges wear over a window
    no shorter than the longest epoch (below). Set aside first, it is named for
    its length, and the re-grid's refusal of a single sample cannot fail the
    whole participant. It is a technical floor and no
    more: ``epoching.epoch_raw_signal`` on its own gives a row to any epoch
    holding a sample, the part-filled first and last epochs of every recording
    included. A session too short for an epoch is named for that alone,
    whatever else would set it aside.

    **A session shorter than the wear method's window is set aside.** Each
    wear method judges wear over a window, and scikit-digital-health refuses a
    session holding fewer samples than one window: ``"accel_threshold"``'s is
    ``AccelThresholdWearDetection``'s ``window_length`` (60 minutes unless
    ``wear_kwargs`` sets it, in whole minutes), and ``"detach"``'s is five
    minutes (:data:`DETACH_WINDOW_MIN`), fixed by the library whatever
    ``wear_kwargs`` sets. Such a session is set aside as one without
    temperature is under DETACH: named in a warning and in
    ``qc["sessions_set_aside"]`` with the cause (:data:`SHORTER_THAN_WEAR_WINDOW`
    or :data:`DETACH_SHORTER_THAN_WEAR_WINDOW`), while the subject's other
    sessions are processed; a subject with no session left is refused
    (``ParticipantRefused``). It is found on the signal and at the rate the
    wear step would be given (after the re-grid), counted as the library
    counts, so a session is set aside exactly when the library would refuse it
    for its length: under ``"detach"``, for DETACH's ``window_size`` a whole
    number of seconds (the default) or ``"original"``, and for ``"scaled"``
    from 10 to 300 Hz. With ``"scaled"`` outside them DETACH refuses more
    (:data:`DETACH_WINDOW_MIN`).

    **A session with no worn time is kept.** Under either wear method, a
    session in which no worn stretch is found keeps its rows, ``wear_flag``
    ``False`` on each. Under ``"detach"`` a warning names it
    (:data:`DETACH_FOUND_NO_WEAR`), because that verdict can be wrong on a cool
    recording that begins still.

    **Temperature is decided per session.** A session whose temperature
    column holds no value -- a multi-session adapter pads a session that has
    none with ``NaN`` -- is a session without temperature
    (:func:`_session_signal`), exactly as for a device that records none. In
    the subject's ``qc``, a temperature entry is reduced over the sessions
    that have temperature, ``None`` only when none has, and
    ``n_sessions_without_temperature`` counts the others.

    Nothing else is affected: ENMO, MAD, epoching, HDCZA, Cole-Kripke,
    staging and every canonical column are computed identically. ``skdh``'s
    own internal temperature-based wear gate inside ``Sleep`` is already
    disabled by default here for an unrelated reason (see
    ``sensors/accelerometer/sleep_window.py``), so it costs nothing further.
    """
    # Step 0: every step's settings, before any file is read, so a setting that
    # would fail every session costs no reading and no processing.
    check_epoch_settings(
        sensor=sensor,
        sensors=sensors,
        eda_kwargs=eda_kwargs,
        bvp_kwargs=bvp_kwargs,
        epoch_length_s=epoch_length_s,
        metrics=metrics,
        fs=fs,
        resample_hz=resample_hz,
        calibration_kwargs=calibration_kwargs,
        wear_method=wear_method,
        wear_kwargs=wear_kwargs,
        fill_values=fill_values,
        day_window=day_window,
        sleep_kwargs=sleep_kwargs,
        accel_magnitude_max_g=accel_magnitude_max_g,
        temperature_range_c=temperature_range_c,
        min_temperature_coverage=min_temperature_coverage,
        skin_temperature_range_c=skin_temperature_range_c,
    )
    sensors = _resolve_sensors(sensor, sensors)

    # Step 1: fetch() -> adapt() -- get this subject's raw signal table
    # (time/session_id/x/y/z/temperature, still in the device's native units)
    # into memory via the dataset adapter, reading only the streams of the
    # sensors asked for where the adapter keeps one stream per file.
    raw, metadata = _read_subject(
        data_root,
        subject_id,
        dataset=dataset,
        fetch_kwargs=_with_sensor_streams(fetch_kwargs, dataset=dataset, sensors=sensors),
    )
    # temp_avg's range from what the adapter says its channel measures -- the
    # declaration the calibration keys on -- unless the caller gave one.
    if temperature_range_c is None:
        temperature_range_c = _temperature_range_for(metadata.get("temperature_kind"))
    temperature_range_c = tuple(float(v) for v in temperature_range_c)
    # A shallow copy: the accelerometer frame is taken out of it below, so that
    # nothing but this function holds it, and the adapter's own dict is left as it was.
    frames = dict(_as_modality_frames(raw, dataset=dataset))
    raw = frames[rawsignal.MODALITY_ACCELEROMETER]

    missing = [s for s in sensors if s not in frames]
    # A sensor the device has no stream for at all, or whose own stream the caller's ``streams`` leaves out, is a
    # setting's error, not missing data: refused, as before.
    streams = (fetch_kwargs or {}).get("streams")
    no_stream = [s for s in missing if not _adapter_streams(dataset, s)]
    if no_stream:
        raise ParticipantRefused(
            f"the {dataset} adapter reads no {' or '.join(no_stream)} (it gives "
            f"{', '.join(sorted(frames))} only): leave {' and '.join(no_stream)} out of sensors to build the "
            "other signals."
        )
    asked = None if streams is None else {str(stream).casefold() for stream in streams}
    not_read = [s for s in missing
                if asked is not None and not {own.casefold() for own in _own_streams(dataset, s)} & asked]
    if not_read:
        raise ParticipantRefused(
            f"the streams asked of the {dataset} adapter ({', '.join(map(str, streams))}) leave out "
            + " and ".join(f"{s}'s own ({', '.join(_own_streams(dataset, s))})" for s in not_read)
            + f": add them, or leave {' and '.join(not_read)} out of sensors to build the other signals."
        )
    for name in missing:
        # An adapter leaves out a signal no session holds a sample of (its file empty in every session). The
        # participant is built from what they have, as for a session without that signal: every session is given
        # no sample of it, so its channels stay empty and each session's quality record says it was skipped. The
        # warning waits until the participant is known to be built (below).
        frames[name] = pd.DataFrame()

    if source is None:
        source = metadata.get("source")
    if not source:
        raise ValueError(
            f"{subject_id}: no source could be determined. The {dataset!r} adapter "
            "reports none (its dataset_description.json declares no 'Acronym', or the "
            "file is missing), and none was passed. Every canonical table requires a "
            "populated source, so this cannot be defaulted -- declare an Acronym at the "
            "dataset root, or pass source= explicitly."
        )

    # Steps 2-8 run ONCE PER SESSION, never once per subject. A session is a
    # deployment: the device went on a wrist, stayed there, and came off. Two
    # sessions of the same person can be weeks apart and, on the E4, on
    # different hardware. Every stage below carries a per-deployment assumption
    # that pooling would violate --
    #
    #   - van Hees autocalibration fits ONE offset/scale sphere. Pooling fits a
    #     single correction to several devices, or to one device whose mounting
    #     changed, and silently splits the difference.
    #   - non-wear detection and its gap-fill would read the days between two
    #     sessions as one enormous non-wear bout, then fill it with synthetic
    #     samples -- absence rendered as data.
    #   - HDCZA's day windows and Cole-Kripke's rolling context would both span
    #     that same fabricated gap.
    #
    # Grouped with `factorize`, not `groupby`. Two reasons, both load-bearing:
    #
    #   - A dataset with no session concept writes <NA> in every row, and that
    #     is ONE group, not zero. `groupby(dropna=False)` on an all-<NA>
    #     nullable-string column raises inside pandas, which builds a
    #     Categorical whose categories would have to contain <NA>.
    #   - `factorize(use_na_sentinel=False)` numbers groups in order of first
    #     appearance, so read order is preserved without a sort over what can
    #     be tens of millions of rows.
    session_ids = (
        raw[rawsignal.SESSION_COLUMN]
        if rawsignal.SESSION_COLUMN in raw.columns
        else pd.Series(pd.NA, index=raw.index, dtype="string")
    )
    codes, labels = pd.factorize(session_ids, use_na_sentinel=False)

    # The extra modalities are sliced by session the same way, but on their own
    # axes: `factorize` numbers the accelerometer's sessions, and each other
    # frame is matched by *label*, never by position. Two frames of one session
    # have different lengths by construction (an E4 session's streams end
    # tens of seconds apart), so a positional slice would be silently wrong.
    extra_sensors = tuple(s for s in sensors if s != rawsignal.MODALITY_ACCELEROMETER)

    # The chain's parameters, gathered once: they are the same for every
    # session of the subject, and passing them as one object is what keeps
    # `_process_session`'s signature to the things that differ per session.
    settings = _ChainSettings(
        epoch_length_s=epoch_length_s,
        metrics=metrics,
        fs=fs,
        resample_hz=resample_hz,
        calibration_kwargs=calibration_kwargs,
        wear_method=wear_method,
        wear_kwargs=wear_kwargs,
        fill_values=fill_values,
        day_window=day_window,
        sleep_kwargs=sleep_kwargs,
        accel_magnitude_max_g=accel_magnitude_max_g,
        temperature_range_c=temperature_range_c,
        min_temperature_coverage=min_temperature_coverage,
        skin_temperature_range_c=skin_temperature_range_c,
        eda_kwargs=eda_kwargs,
        bvp_kwargs=bvp_kwargs,
    )

    # Every session's rows are cut out before the first session is processed, so
    # that the subject's whole raw table can be let go: each session's rows are
    # then freed as soon as its own chain has re-gridded them, instead of the
    # table staying whole until the last session is done. The single-session
    # case is the overwhelmingly common one and is also the largest: a week at
    # 100 Hz is tens of millions of rows. Masking would build a boolean array that
    # long and then copy the whole frame, to arrive back at the frame we already
    # have, so it is taken as it is.
    pending = (
        [raw] if len(labels) == 1 else [raw[codes == code] for code in range(len(labels))]
    )
    del raw, codes, session_ids
    frames.pop(rawsignal.MODALITY_ACCELEROMETER)

    # The sessions set aside by rule before any is processed -- each named, with
    # the cause, in a warning and in the quality record -- while the subject's
    # other sessions are processed. Decided first, so a subject with none left
    # is refused at the boundary rather than after hours of work on the others.
    # A refusal, not a crash: the same recordings give the same answer every
    # time.
    #
    # On every wear method, a session too short to fill one epoch: no row can be
    # made from it. Set aside here, it is named for its length whatever else
    # would set it aside, and the re-grid, which refuses a single sample by
    # failing the whole participant, never sees it; a longer one is left to the
    # wear method's window, below. Checked on the recorded times, before the
    # re-grid.
    too_short = {}
    for code, session_label in enumerate(labels):
        short = _shorter_than_one_epoch(pending[code][rawsignal.TIME_COLUMN].to_numpy(), epoch_length_s)
        if short is not None:
            too_short[code] = (_session_name(session_label), short)
    # DETACH reads the temperature, so under it a session without one is set
    # aside too; a session too short for an epoch is named for that alone.
    without_temperature = {
        code: name
        for code, name in (
            _sessions_without_temperature(pending, labels) if wear_method == "detach" else {}
        ).items()
        if code not in too_short
    }
    # Each set-aside session's name and cause, by its position.
    set_aside = {**{code: name for code, (name, _) in too_short.items()}, **without_temperature}
    set_aside_why = {
        **dict.fromkeys(too_short, SHORTER_THAN_ONE_EPOCH),
        **dict.fromkeys(without_temperature, DETACH_NO_TEMPERATURE),
    }
    if set_aside and len(set_aside) == len(labels):
        raise ParticipantRefused(
            _every_session_set_aside(set_aside, set_aside_why, epoch_length_s=epoch_length_s)
        )

    per_session: list[dict] = []
    # The sessions set aside, as (name, cause, the session's own numbers or
    # None): without a temperature under DETACH and too short for an epoch,
    # found above, and shorter than the wear method's window, found while
    # processed. Warned of once another session is known to be processed, since
    # under either wear method every session left may yet be set aside, and a
    # warning saying the others are processed must not come before a refusal.
    aside_warned: list[tuple[str, str, str | None]] = [
        *((name, DETACH_NO_TEMPERATURE, None) for name in without_temperature.values()),
        *((name, SHORTER_THAN_ONE_EPOCH, short) for name, short in too_short.values()),
    ]
    for code, session_label in enumerate(labels):
        if code in set_aside:
            pending[code] = None
            continue
        # Taken out of `pending`, so that the arrays handed to the chain hold the
        # session's rows and nothing else does.
        signal = _session_signal(pending[code])
        pending[code] = None
        extra_chunks = {
            name: _session_slice(frames[name], session_label) for name in extra_sensors
        }
        try:
            per_session.append(
                _process_session(
                    signal,
                    extra_chunks=extra_chunks,
                    subject_id=subject_id,
                    session_label=session_label,
                    participant_id=participant_id,
                    source=source,
                    metadata=metadata,
                    settings=settings,
                )
            )
        except _SetAside as aside:
            session_name = _session_name(session_label)
            set_aside[code], set_aside_why[code] = session_name, aside.reason
            aside_warned.append((session_name, aside.reason, aside.detail))
    if per_session:
        # Warned of only where another session was processed, so that the warning's last sentence holds.
        for session_name, reason, detail in aside_warned:
            warnings.warn(
                f"{subject_id}/{session_name}: set aside: {reason}"
                + ("" if detail is None else f" ({detail})")
                + ". The participant's other sessions are processed.",
                stacklevel=2,
            )
    if not per_session and set_aside:
        # Every session left was set aside while it was processed, each
        # shorter than its wear method's window, and any other before, too
        # short for an epoch or, under DETACH, without a temperature. The
        # refusal names them all, each with its cause; none was warned of,
        # since every warning waits for a processed session.
        raise ParticipantRefused(
            _every_session_set_aside(set_aside, set_aside_why, epoch_length_s=epoch_length_s)
        )
    # Said only now that the participant is not refused for its sessions, so the warning's words hold.
    for name in missing:
        words, columns = _MISSING_SIGNAL_WORDS[name]
        warnings.warn(
            f"{subject_id}: no session holds a sample of {words}, so the participant is built without it: "
            f"its {columns} empty.",
            stacklevel=2,
        )

    epochs = _concat_sessions([s["epochs"] for s in per_session], sort_on="timestamp")
    nightly = _concat_sessions([s["nightly"] for s in per_session], sort_on=None)
    minute_sleep = _concat_sessions([s["minute_sleep"] for s in per_session], sort_on=None)

    # Step 9: the conformance gate, at the boundary where this package hands its own
    # output over. Run unconditionally: it is cheap next
    # to the pipeline that produced the frame, and an adapter or pipeline change
    # that breaks the contract should surface here rather than several stages
    # downstream in someone else's code. It also catches the ways sessions can
    # collide: two deployments over the same epochs duplicate a
    # (participant_id, timestamp) key, and two interleaved within a day overlap.
    schema.assert_canonical_epochs(epochs)


    return {
        "epochs": epochs,
        "nightly": nightly,
        "minute_sleep": minute_sleep,
        "provenance": {
            # Which adapter produced this subject's raw signal. Recorded
            # because a derivative that cannot say where it came from is one
            # nobody can audit later -- the same reason source, epoch_length_s
            # and the QC thresholds ride on their own rows.
            "dataset": dataset,
            # Which pipelines actually ran. A store built with sensors=
            # ("accelerometer",) and one built with all three differ only in
            # whether some columns are null, which is indistinguishable from a
            # cohort whose device records no EDA unless this is written down.
            "sensors": list(sensors),
            "time_axis": metadata["time_axis"],
            # The rate every session agrees on, else None -- never the first
            # session's, which would misreport a subject whose deployments ran
            # at 100 Hz and 12.5 Hz. `sessions[i]["fs"]` below holds each one.
            "fs": _reduce(
                [s["fs"] for s in per_session], np.ones(len(per_session)), "const"
            ),
            # Recorded because it now varies by device: which non-wear
            # backend ran is not recoverable from the epoch table, and
            # wear_flag means something slightly different under each.
            # Whether the recording HAD a temperature channel is reported
            # once, in qc["has_temperature"] below, next to the bounds it
            # governs -- not duplicated here, where the two could drift.
            "wear_method": wear_method,
            # The recording's IANA timezone, validated at read time so a bad
            # zone name points at the source file rather than at a window sweep
            # that may not run until much later. `None` means the recording
            # declares none (or its sessions disagree, which is the zone
            # change timebase.py explicitly does not model) -- downstream that
            # means the DST check cannot run, not that it ran and found
            # nothing. Pass this into extract_classical_features(timezone=...).
            "timezone": timebase.validate_timezone(metadata["timezone"]),
            # False only where the adapter's sessions declare different zones
            # (each session localised in its own; ``timezone`` above is then
            # None): one zone per recording still holds, one per participant
            # does not.
            "single_timezone_assumed": len(
                {s.get("RecordingTimezone") for s in (metadata.get("sessions") or [])}
            ) <= 1,
            # The ADAPTER's own per-session sidecars, exactly as
            # `adapt_subject` reported them -- distinct from the `sessions` key
            # below, which is this pipeline's per-session report (fs, sample
            # counts, resampling, QC).
            #
            # Carried because some adapters COMPUTE per-deployment provenance
            # that exists nowhere else and cannot be recovered from the epoch
            # table: E4 reconstructs its time axis and holds its 4 Hz
            # temperature onto the 32 Hz accelerometer grid, and both
            # operations are only auditable if what they did travels with the
            # output. An adapter that merely echoes a metadata file on disk
            # (the Axivity pathway's meta.json) loses nothing by this being ignored.
            #
            # A separate key rather than a merge into `sessions`: the two are
            # indexed differently -- a subject can have adapter sidecars for
            # sessions the pipeline then grouped differently -- and conflating
            # them would silently pick one shape.
            "adapter_sessions": metadata.get("sessions"),
            # Subject-level roll-ups, each reduced the way its own field
            # actually combines -- counts summed, fractions sample-weighted,
            # per-recording constants required to agree (_SESSION_REDUCTIONS).
            "resampling": _aggregate_resampling(per_session),
            # The sessions set aside (too short to fill one epoch, DETACH could
            # not read them, or shorter than either wear method's window) are in no
            # other entry, so the subject's qc names them, each with its cause.
            "qc": {
                **_aggregate_qc(per_session),
                "sessions_set_aside": [
                    {"session_id": set_aside[code], "reason": set_aside_why[code]}
                    for code in sorted(set_aside)
                ],
            },
            # ...and the same facts kept per deployment, because several of
            # them do not roll up at all. Collapsing `calibrated` to one bool
            # would turn "one of this person's four sessions failed to
            # calibrate" into either a clean pass or a total failure, and
            # neither is true. `n_sessions_calibrated` is the honest scalar:
            # sessions with a calibration fit APPLIED (a rejected fit is not).
            "sessions": [
                {
                    "session_id": s["session_id"],
                    "n_samples": s["n_samples"],
                    "fs": s["fs"],
                    "device_fs": s["device_fs"],
                    "resampling": s["resampling"],
                    "qc": s["qc"],
                    # The coefficients of the calibration fit applied, or
                    # None, so a degenerate applied fit can be seen; and of a
                    # fit attempted and rejected, or None, never applied, with
                    # the reason it was rejected.
                    "calibration_applied_fit": s["calibration_applied_fit"],
                    "calibration_rejected_fit": s["calibration_rejected_fit"],
                    "calibration_rejected_reason": s["calibration_rejected_reason"],
                    "calibration_fit_report": s["calibration_fit_report"],
                    # Per-modality reports, one key per extra sensor that ran.
                    # Empty for an accelerometer-only run, which is different
                    # from absent -- it says the run was accelerometer-only.
                    "modalities": s["modalities"],
                }
                for s in per_session
            ],
            "n_sessions": len(per_session),
            "n_sessions_calibrated": sum(
                1 for s in per_session if s["qc"]["calibrated"]
            ),
            # Of those, the sessions whose applied fit is a last fit that did
            # not meet the target. The participant's calibration_target_met
            # is None as soon as one session had no fit applied, so it cannot
            # say that another session's fit missed the target; this can.
            "n_sessions_calibrated_above_target": sum(
                1 for s in per_session
                if s["qc"]["calibrated"] and s["qc"]["calibration_target_met"] is False
            ),
            # Sessions in which HDCZA examined no day window, so every epoch's
            # sleep_stage is <NA> and the interval table has no night.
            # A scalar for the same reason n_sessions_calibrated is one.
            "n_sessions_without_night": sum(
                1 for s in per_session if s["qc"]["n_nightly_rows"] == 0
            ),
        },
    }


#: How each field combines across a subject's sessions. ``"sum"`` for counts,
#: ``"weighted"`` for fractions and rates (sample-weighted -- a 2-hour session
#: and a 50-hour one are not two equal opinions about how much of the recording
#: was worn), ``"any"``/``"all"`` for booleans.
#:
#: **A field not listed here is treated as a per-recording constant**, which is
#: the safe default: constants are carried through, and sessions that disagree
#: report ``None``. Nothing is dropped for being unlisted -- an enumerated
#: list silently loses every field added after it was written.
_SESSION_REDUCTIONS: dict[str, str] = {
    # raw-signal QC
    "n_timestamp_violations": "sum",
    "read_errors": "sum",
    "frac_accel_axis_saturated": "weighted",
    "frac_accel_out_of_range": "weighted",
    "frac_temperature_out_of_range": "weighted",
    "has_temperature": "any",
    # post-processing QC
    "wear_fraction": "weighted",
    "wear_fraction_recorded": "weighted",
    "calibrated": "all",
    # True only where every session's applied fit met the target; None where a
    # session had none applied, as `calibrated` is then False.
    "calibration_target_met": "all",
    "calibration_rejected": "any",
    "calibration_temperature_term": "const",
    "calibration_gravity_band_g": "const",
    "calibration_max_gain_difference": "const",
    "calibration_apply_fit_above_target": "const",
    "n_nightly_rows": "sum",
    # clipped, stuck and flat windows: shares of the windows, weighted as the
    # other shares are; the still windows as counts, so they add up.
    "frac_windows_clipping": "weighted",
    "frac_windows_axis_stuck": "weighted",
    "frac_windows_axis_flat_while_moving": "weighted",
    "n_still_windows": "sum",
    "n_still_windows_below_gravity_band": "sum",
    "n_still_windows_above_gravity_band": "sum",
    # wear versus skin temperature: counts, so a subject is the sum of
    # its sessions and any fraction is derived once, by the reader.
    "n_epochs_temperature_checked": "sum",
    "n_epochs_nonwear": "sum",
    "n_epochs_nonwear_warm": "sum",
    "n_epochs_worn": "sum",
    "n_epochs_worn_cold": "sum",
    # resampling provenance
    "n_samples_in": "sum",
    "n_samples_out": "sum",
    "n_unmatched": "sum",
    "n_grid_ticks": "sum",
    "achieved_hz_in": "weighted",
}


#: The per-session QC entries that describe the session's temperature. Each is
#: ``None`` for a session without temperature, and the subject's value comes
#: from the sessions that have one (:func:`_aggregate_qc`): a session that
#: recorded none does not make the others' counts unknown.
_TEMPERATURE_QC_FIELDS: frozenset[str] = frozenset({
    "temperature_range_c",
    "frac_temperature_out_of_range",
    "temp_avg_range_c",
    "skin_temperature_range_c",
    "n_epochs_temperature_checked",
    "n_epochs_nonwear",
    "n_epochs_nonwear_warm",
    "n_epochs_worn",
    "n_epochs_worn_cold",
})

#: Why DETACH sets a session aside: the words of its warning and of its entry
#: in ``qc["sessions_set_aside"]``.
DETACH_NO_TEMPERATURE: str = (
    "--wear-method detach reads the temperature, and this session has none "
    "(none was read for it, or none of its readings has a value)"
)

#: Why ``wear_method="accel_threshold"`` sets a session aside: the session is
#: shorter than the window the method judges wear over (scikit-digital-health's
#: ``AccelThresholdWearDetection``, its ``window_length``), which the library
#: refuses. The words of the warning and of the entry in
#: ``qc["sessions_set_aside"]``.
SHORTER_THAN_WEAR_WINDOW: str = (
    "--wear-method accel_threshold judges wear over a window longer than this "
    "session, so it cannot judge this session"
)

#: The window, in minutes, that ``wear_method="detach"`` judges wear over, and
#: so the shortest session it can judge. scikit-digital-health's
#: ``DETACH.predict`` counts it in samples as ``int(fs * 60 * 5)`` and refuses
#: a session holding fewer (``Window length is larger than the computation
#: axis``). The library fixes it inside ``predict`` and exposes it neither as a
#: constant nor as a setting (DETACH's ``window_size`` sets another window, of
#: seconds, over which the temperature is averaged), so it is stated here, and a
#: test holds it to the library at the boundary. It is the shortest session
#: DETACH takes for ``window_size`` a whole number of seconds (the default, 1)
#: or ``"original"``, and for ``"scaled"`` from 10 to 300 Hz. With ``"scaled"``
#: below about 10 Hz the temperature filter needs more than nine of its blocks, and a
#: session of five to about eight minutes is refused all the same; above
#: 300 Hz ``"scaled"`` fails at any length. No command passes ``wear_kwargs``.
DETACH_WINDOW_MIN: int = 5

#: Why ``wear_method="detach"`` sets a session aside for its length: the session
#: holds fewer samples than the window DETACH judges wear over
#: (:data:`DETACH_WINDOW_MIN`), which the library refuses. The words of the
#: warning and of the entry in ``qc["sessions_set_aside"]``.
DETACH_SHORTER_THAN_WEAR_WINDOW: str = (
    f"--wear-method detach judges wear over a window of {DETACH_WINDOW_MIN} "
    "minutes, longer than this session, so it cannot judge this session"
)

#: The cause recorded for a session shorter than its wear method's window, by
#: method (:func:`_shorter_than_wear_window`).
_WEAR_WINDOW_CAUSES: MappingProxyType = MappingProxyType({
    "accel_threshold": SHORTER_THAN_WEAR_WINDOW,
    "detach": DETACH_SHORTER_THAN_WEAR_WINDOW,
})

#: What is said of a session in which ``wear_method="detach"`` finds no worn
#: stretch. The session is kept, every epoch recorded as not worn, as the
#: default method records such a session. It is said because DETACH can be
#: wrong here: it ends a stretch of non-wear only on the temperature, which
#: must rise or stay above the method's lower threshold (26 °C), so a recording
#: that begins still and stays cooler than that reads as never worn however much
#: it moves afterwards.
DETACH_FOUND_NO_WEAR: str = (
    "--wear-method detach finds no time worn in this session, so every epoch is recorded as not worn. "
    "DETACH ends a period of non-wear only when the temperature rises or stays above its lower threshold "
    "(26 °C by default), so a session that begins with the device still, in a cool place, can read as never "
    "worn although it was: check its movement and temperature, or use --wear-method accel_threshold, which "
    "judges from movement alone"
)

#: Why a session is set aside on every wear method: its samples cover less than
#: one epoch (:func:`_shorter_than_one_epoch`). No row can be made from such a
#: session: the re-grid needs two samples, and each wear method judges wear over
#: a window no shorter than the longest epoch. Set aside first, it is named for
#: its length, and the re-grid's refusal of a single sample cannot fail the
#: whole participant. A technical floor, not a
#: threshold on how much recording is enough. The words of the warning and of
#: the entry in ``qc["sessions_set_aside"]``.
SHORTER_THAN_ONE_EPOCH: str = "this session is too short to fill one epoch"


class _SetAside(Exception):
    """Raised by :func:`_process_session` for a session the chain sets aside by rule.

    ``reason`` is the cause recorded in ``qc["sessions_set_aside"]``; ``detail``
    the session's own numbers, added to the warning.
    """

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def _session_name(session_label) -> str:
    """A session's name in a warning and in ``qc["sessions_set_aside"]``: its label, or ``"<no session>"``."""
    return "<no session>" if pd.isna(session_label) else str(session_label)


def _shorter_than_one_epoch(time, epoch_length_s: int) -> str | None:
    """How a session falls short of one epoch, or ``None`` when it does not.

    A session fills one epoch when its samples cover at least ``epoch_length_s``
    seconds, a sample covering the mean interval between the session's samples:
    ``n`` samples spanning ``t`` seconds from the first to the last cover
    ``n * t / (n - 1)``, so ``n`` samples at a steady rate ``f`` cover ``n / f``
    and a session holding exactly one epoch's samples at its own rate is not
    short. A single sample, or samples that all share one time, cover none. The
    measure reads the session's recorded times alone, so it needs no nominal
    rate and is the same on every device, with the re-grid on or off. Compared
    in whole nanoseconds, so the boundary is exact.
    """
    # A view, not a copy: a week at 100 Hz is tens of millions of times.
    ns = np.asarray(time, dtype="datetime64[ns]").view("int64")
    n = len(ns)
    if n < 2:
        return f"{n:,} sample{'' if n == 1 else 's'}, where an epoch is {epoch_length_s} s"
    span_ns = int(ns.max()) - int(ns.min())
    if span_ns * n >= epoch_length_s * 1_000_000_000 * (n - 1):
        return None
    return (f"{n:,} samples covering {span_ns * n / (n - 1) / 1e9:g} s, where an epoch is "
            f"{epoch_length_s} s")


def _every_session_set_aside(set_aside: dict, why: dict, *, epoch_length_s: int) -> str:
    """The refusal of a participant every session of which is set aside, naming each with its cause.

    ``set_aside`` and ``why`` hold each session's name and cause by its position.
    Where every session has the same cause the message states it once, in that
    cause's own words; otherwise each session is named with its own.
    """
    codes = sorted(set_aside)
    names = ", ".join(str(set_aside[code]) for code in codes)
    causes = {why[code] for code in codes}
    if causes == {DETACH_NO_TEMPERATURE}:
        return (f"--wear-method detach needs a temperature, and no session of this participant has one ({names}), "
                "so every session is set aside. --wear-method accel_threshold, the default, reads movement alone.")
    if causes == {SHORTER_THAN_WEAR_WINDOW}:
        return (f"every session is set aside, each shorter than the window --wear-method accel_threshold judges "
                f"wear over ({names}), so none is left to process. --wear-method detach needs a session of five "
                "minutes or more.")
    if causes == {DETACH_SHORTER_THAN_WEAR_WINDOW}:
        return (f"every session is set aside, each shorter than the window of {DETACH_WINDOW_MIN} minutes "
                f"--wear-method detach judges wear over ({names}), so none is left to process.")
    if causes == {SHORTER_THAN_ONE_EPOCH}:
        return (f"every session is set aside, each too short to fill one epoch of {epoch_length_s} s ({names}), so "
                "none is left to process.")
    return ("every session is set aside, so none is left to process: "
            + "; ".join(f"{set_aside[code]} ({why[code]})" for code in codes) + ".")


def _shorter_than_wear_window(time, fs: float | None, settings: "_ChainSettings") -> str | None:
    """How a session falls short of the wear method's window, or ``None`` when it does not.

    Each wear method judges wear over a window, and scikit-digital-health
    refuses a session holding fewer samples than one (``Cannot have a window
    length larger than the computation axis``, or ``Window length is larger
    than the computation axis``): only such a session is set aside. The window,
    the rate and the count are the library's own:

    - ``"accel_threshold"``: ``AccelThresholdWearDetection``'s
      ``window_length`` (from ``wear_kwargs``, else its default of 60
      minutes), counted as ``int(window_length * 60 * fs)``;
    - ``"detach"``: :data:`DETACH_WINDOW_MIN` (five minutes), counted as
      ``int(fs * 60 * 5)``, whatever ``wear_kwargs`` sets. That is exactly
      what DETACH refuses for its ``window_size`` a whole number of seconds or
      ``"original"``, and for ``"scaled"`` from 10 to 300 Hz (see
      :data:`DETACH_WINDOW_MIN` for ``"scaled"`` outside them).

    ``fs`` is the rate the wear step is given, or, where none is given, the
    library's estimate from the times, which both methods make in the same way
    (``predict``'s, from the samples 1,000 to 5,000). Each count is written in
    its library's order of operations, so that a rate which is not a whole
    number gives the library's count to the sample.
    """
    detach = settings.wear_method == "detach"
    window_min = (
        DETACH_WINDOW_MIN if detach else AccelThresholdWearDetection(**(settings.wear_kwargs or {})).wlen
    )
    unix = timebase.to_unix_seconds(time)
    rate = fs
    if rate is None:
        steps = np.diff(unix[1000:5000])
        rate = 1 / float(np.mean(steps)) if len(steps) else float("nan")
    if not np.isfinite(rate):
        return f"{len(unix):,} samples, too few to estimate the rate the window is counted in"
    needed = int(rate * 60 * window_min) if detach else int(window_min * 60 * rate)
    if needed <= len(unix):
        return None
    return (f"{len(unix):,} samples at {rate:g} Hz where a window of {window_min:g} minutes "
            f"is {needed:,}")


def _reduce(values: list, weights: np.ndarray, how: str):
    """Combine one field across sessions, preserving its ``None`` semantics.

    ``None`` means "this could not be established", never "zero". So a field that is ``None`` for any session is ``None`` for
    the subject: a partial sum would read as a complete one.
    """
    if any(v is None for v in values):
        return None
    if how == "sum":
        return int(sum(values))
    if how == "weighted":
        total = float(weights.sum())
        if not total:
            return float("nan")
        return float((np.asarray(values, dtype="float64") * weights).sum() / total)
    if how == "any":
        return bool(any(values))
    if how == "all":
        return bool(all(values))
    # A per-recording constant. Sessions that disagree have no single value,
    # resolved the way provenance.agreed_value resolves every other
    # cross-session disagreement -- report none rather than silently pick one.
    # Compared by `repr`, exactly as `agreed_value` does, so an unhashable
    # value (a dict-valued report) compares by content instead of raising the
    # `TypeError` a set of the values would.
    unique = {repr(v) for v in values}
    return values[0] if len(unique) == 1 else None


def _aggregate_sessions(reports: list[dict], weights: np.ndarray) -> dict:
    """Roll a list of per-session report dicts up into one, key by key.

    Driven by the keys actually present rather than by a fixed list, so a field
    added upstream is carried through instead of disappearing here. Key order
    follows the first report, so a single-session subject gets back a dict
    identical to the one it would have produced before the pipeline became
    per-session -- which is what makes this refactor checkable byte for byte
    against an existing store.
    """
    return {
        field: _reduce(
            [r[field] for r in reports],
            weights,
            _SESSION_REDUCTIONS.get(field, "const"),
        )
        for field in reports[0]
    }


def _aggregate_qc(per_session: list[dict]) -> dict:
    """Roll per-session QC reports up to one subject-level report.

    The temperature entries (:data:`_TEMPERATURE_QC_FIELDS`) are reduced over
    the sessions that have a temperature, and are ``None`` only when none has:
    a session without temperature reports them ``None``, which would otherwise
    make the subject's value unknown. ``n_sessions_without_temperature``,
    placed after ``has_temperature``, counts the sessions left out of them.
    """
    weights = np.array([s["n_samples"] for s in per_session], dtype="float64")
    reports = [s["qc"] for s in per_session]
    aggregated = _aggregate_sessions(reports, weights)
    # A report that does not say whether its session had a temperature is
    # reduced field by field, as any other.
    if "has_temperature" not in aggregated:
        return aggregated
    with_temperature = [i for i, r in enumerate(reports) if r["has_temperature"]]
    for field in _TEMPERATURE_QC_FIELDS & set(aggregated):
        aggregated[field] = (
            _reduce(
                [reports[i][field] for i in with_temperature],
                weights[with_temperature],
                _SESSION_REDUCTIONS.get(field, "const"),
            )
            if with_temperature
            else None
        )
    ordered: dict = {}
    for field, value in aggregated.items():
        ordered[field] = value
        if field == "has_temperature":
            ordered["n_sessions_without_temperature"] = len(reports) - len(with_temperature)
    return ordered


def _aggregate_resampling(per_session: list[dict]) -> dict | None:
    """Roll per-session resampling provenance up, or ``None`` if it did not run.

    ``None`` here has one meaning only -- resampling was disabled. A subject
    whose sessions disagree about that is a bug in the caller, not a state to
    represent, so it raises rather than picking a side.

    Sessions re-gridded at **different** rates (``resample_hz="nominal"`` on a
    subject whose deployments were configured differently) roll ``target_hz``
    up to ``None`` like any disagreeing constant, and ``achieved_hz_in`` to
    ``None`` too: a sample-weighted mean of a 100 Hz and a 12.5 Hz recording is
    a rate no session ran at. The per-session reports keep both.
    """
    reports = [s["resampling"] for s in per_session]
    if all(r is None for r in reports):
        return None
    if any(r is None for r in reports):
        raise ValueError(
            "resampling ran for some of this subject's sessions but not others; "
            "resample_hz applies to the whole subject"
        )
    weights = np.array([s["n_samples"] for s in per_session], dtype="float64")
    aggregated = _aggregate_sessions(reports, weights)
    if aggregated.get("target_hz") is None and "achieved_hz_in" in aggregated:
        aggregated["achieved_hz_in"] = None
    return aggregated


def _concat_sessions(frames: list[pd.DataFrame], *, sort_on: str | None) -> pd.DataFrame:
    """Concatenate per-session frames, preserving dtypes on the empty path.

    ``pd.concat`` of an empty list raises, and concatenating frames where every
    one is empty can widen dtypes -- both matter because a session that yields
    no detected night is normal, not exceptional.
    """
    if not frames:
        raise ValueError("no sessions produced output")
    if len(frames) == 1:
        combined = frames[0]
    else:
        combined = pd.concat(frames, ignore_index=True)
    if sort_on is not None and not combined.empty:
        combined = combined.sort_values(sort_on, kind="stable").reset_index(drop=True)
    return combined


def _session_slice(frame: pd.DataFrame, session_label) -> pd.DataFrame:
    """One session's rows of a non-accelerometer modality frame.

    Matched by ``session_id`` **label**, never by position: two modalities of
    the same deployment stop when their own buffers do, so their frames differ
    in length (tens of seconds within one E4 session) and a positional slice would
    quietly mis-attribute the tail of one session to the next.

    ``pd.NA`` is a label like any other here -- a dataset with no session
    concept writes it in every row, which is one group, not zero.
    """
    if rawsignal.SESSION_COLUMN not in frame.columns:
        # No session column at all: the whole frame is the single session, and
        # only the no-session label can legitimately ask for it.
        return frame if pd.isna(session_label) else frame.iloc[:0]
    ids = frame[rawsignal.SESSION_COLUMN]
    mask = ids.isna() if pd.isna(session_label) else (ids == session_label)
    # `na_value=False` before the cast: `to_numpy(dtype=bool)` RAISES on <NA>, and
    # `ids == session_label` is <NA> wherever `ids` is, on a nullable string column.
    # A row whose session is unknown is not the session asked for, so it is excluded --
    # which keeps this branch exactly complementary to the `ids.isna()` one above.
    return frame[mask.to_numpy(dtype=bool, na_value=False)]


def _session_signal(chunk: pd.DataFrame) -> dict:
    """One session's raw rows as the arrays the accelerometer chain reads.

    ``time`` (``datetime64[ns]``), ``accel`` (``(N, 3)``) and ``temperature``
    (``(N,)``, or ``None`` for a session without temperature: a device that
    records none -- Axivity ``.cwa`` and GENEActiv ``.bin`` record it,
    ActiGraph ``.gt3x`` does not, and ``readers.channels_for()`` declares
    which -- or a session whose temperature holds no value, as a multi-session
    adapter pads a session whose file is missing or empty), each in the dtype
    the adapter gave it. A dict, because :func:`_process_session` takes the
    arrays out of it: once nothing else holds them, the session's raw rows are
    freed as soon as the chain has re-gridded them.
    """
    return {
        "time": chunk[rawsignal.TIME_COLUMN].to_numpy(),
        "accel": chunk[list(rawsignal.ACCEL_COLUMNS)].to_numpy(),
        "temperature": (
            chunk[rawsignal.TEMPERATURE_COLUMN].to_numpy()
            if _has_temperature(chunk)
            else None
        ),
    }


def _has_temperature(chunk: pd.DataFrame) -> bool:
    """Whether one session's raw rows carry a temperature with at least one value."""
    return (
        rawsignal.TEMPERATURE_COLUMN in chunk.columns
        and bool(chunk[rawsignal.TEMPERATURE_COLUMN].notna().any())
    )


def _sessions_without_temperature(pending: list, labels) -> dict:
    """The sessions of ``pending`` without temperature, ``{position: session name}``."""
    return {
        code: _session_name(label)
        for code, label in enumerate(labels)
        if not _has_temperature(pending[code])
    }


#: Each other sensor's signal and the epoch columns it fills, in the words of the warning for a participant with no
#: sample of it.
_MISSING_SIGNAL_WORDS: MappingProxyType = MappingProxyType({
    rawsignal.MODALITY_EDA: ("skin conductance", "eda_* columns are"),
    rawsignal.MODALITY_BVP: ("the pulse wave", "hr_avg, bvp_quality_mean and prv_* are"),
})


def _adapter_streams(dataset: str, sensor: str) -> bool:
    """Whether ``dataset``'s adapter has a stream for ``sensor``: one its ``fetch.STREAMS_BY_SENSOR`` names.

    An adapter that declares no such map (Axivity: one file holds every channel the device has) has a stream for the
    accelerometer alone; a dataset with no adapter, for none.
    """
    from riseup.preprocessing import datasets

    if dataset not in datasets.DATASET_ADAPTERS:
        return False
    by_sensor = getattr(datasets.get_adapter(dataset).fetch, "STREAMS_BY_SENSOR", None)
    return sensor == rawsignal.MODALITY_ACCELEROMETER if by_sensor is None else sensor in by_sensor


def _own_streams(dataset: str, sensor: str) -> tuple[str, ...]:
    """The streams ``dataset``'s adapter reads for ``sensor`` and for no other sensor (``fetch.STREAMS_BY_SENSOR``).

    Skin conductance's own stream is ``EDA`` on the E4, not ``TEMP``, which the accelerometer reads too. A sensor
    whose streams are all shared gives them all. Called only for a sensor :func:`_adapter_streams` found a stream for.
    """
    from riseup.preprocessing import datasets

    by_sensor = datasets.get_adapter(dataset).fetch.STREAMS_BY_SENSOR
    shared = {stream for other, streams in by_sensor.items() if other != sensor for stream in streams}
    return tuple(s for s in by_sensor[sensor] if s not in shared) or tuple(by_sensor[sensor])


def _with_sensor_streams(fetch_kwargs: dict | None, *, dataset: str, sensors: tuple) -> dict | None:
    """``fetch_kwargs`` with ``streams=`` the streams of ``sensors``, where the adapter maps them.

    An adapter that keeps one stream per file (E4, EmbracePlus) declares in
    ``fetch.STREAMS_BY_SENSOR`` the streams each sensor pipeline reads, so a
    run asking for fewer sensors reads fewer files, and a session missing the
    file of a sensor not asked for is still processed. The streams keep the
    order of the adapter's ``DEFAULT_STREAMS``. A ``streams`` the caller gave
    wins; an adapter declaring no map (Axivity: one file holds every channel),
    or a dataset with no adapter, is given ``fetch_kwargs`` as it came.
    """
    from riseup.preprocessing import datasets

    if dataset not in datasets.DATASET_ADAPTERS or "streams" in (fetch_kwargs or {}):
        return fetch_kwargs
    fetch = datasets.get_adapter(dataset).fetch
    by_sensor = getattr(fetch, "STREAMS_BY_SENSOR", None)
    if by_sensor is None:
        return fetch_kwargs
    wanted = {stream for sensor in sensors for stream in by_sensor[sensor]}
    return {
        **(fetch_kwargs or {}),
        "streams": tuple(stream for stream in fetch.DEFAULT_STREAMS if stream in wanted),
    }


@dataclass(frozen=True)
class _ChainSettings:
    """The accelerometer chain's parameters, as :func:`extract_epochs` took them.

    One object rather than sixteen keyword arguments threaded through
    :func:`_process_session`. Every field is
    documented on :func:`extract_epochs`, which is the public surface and
    keeps its flat signature; this is the internal bundle.
    """

    epoch_length_s: int
    metrics: str | tuple[str, ...]
    fs: float | None
    resample_hz: float | str | None
    calibration_kwargs: dict | None
    wear_method: str
    wear_kwargs: dict | None
    fill_values: dict | None
    day_window: tuple[int, int]
    sleep_kwargs: dict | None
    accel_magnitude_max_g: float | None
    temperature_range_c: tuple[float, float]
    min_temperature_coverage: float
    skin_temperature_range_c: tuple[float, float] | None
    eda_kwargs: dict | None
    bvp_kwargs: dict | None


def _declared_rate(metadata: dict, session_id: str | None) -> float | None:
    """The sampling rate the adapter declares for ``session_id`` (``sampling_frequency_by_session``), or ``None``.

    Recorded only: a value that is not a number is recorded as ``None`` rather than failing a session whose
    processing never reads it (``resample_hz`` other than ``"nominal"``).
    """
    rate = (metadata.get("sampling_frequency_by_session") or {}).get(session_id)
    try:
        return None if rate is None or isinstance(rate, bool) else float(rate)
    except (TypeError, ValueError):
        return None


def _no_sample_reason(metadata: dict, session_id: str | None, modality: str) -> str:
    """Why the adapter says ``session_id`` holds no sample of ``modality`` (``rawsignal.NO_SAMPLE_REASONS_KEY``).

    ``rawsignal.NO_SAMPLES`` where the adapter says nothing: an adapter whose streams cannot be missing names no
    reason, and a stream with no sample is what an empty chunk is.
    """
    said = (metadata.get(rawsignal.NO_SAMPLE_REASONS_KEY) or {}).get(str(session_id)) or {}
    reason = said.get(modality)
    return reason if reason in rawsignal.NO_SAMPLE_REASONS else rawsignal.NO_SAMPLES


def _process_session(
    signal: dict,
    *,
    extra_chunks: dict[str, pd.DataFrame] | None = None,
    subject_id: str,
    session_label,
    participant_id: str,
    source: str,
    metadata: dict,
    settings: _ChainSettings,
) -> dict:
    """Run the accelerometer chain over one session's slice of a raw table.

    Steps 2-8 of :func:`extract_epochs`, in order, for exactly one deployment.
    Split out so that "a session is the unit" is structural rather than a
    comment: nothing in here can see another session's samples.

    Parameters
    ----------
    signal : dict
        One session's rows of the raw signal table, in read order, as
        :func:`_session_signal` gives them. **Consumed**: the arrays are taken
        out of it, and each stage's input is let go once the next stage has
        what it needs, so the session's recorded samples are freed after the
        re-grid and the uncalibrated signal after calibration. Letting them go
        changes no value the chain computes.
    session_label : str or NA
        The session's identifier, or ``pd.NA`` for a dataset with no session
        concept. Carried onto ``nightly``/``minute_sleep`` and into provenance.
    settings : _ChainSettings
        The chain's parameters, identical for every session of the subject.

    Returns
    -------
    dict
        ``epochs``, ``nightly``, ``minute_sleep``, ``qc``, ``resampling``,
        ``calibration_applied_fit``, ``calibration_rejected_fit``,
        ``calibration_rejected_reason``, ``calibration_fit_report``, ``fs``,
        ``device_fs``, ``n_samples`` and ``session_id``.
    """
    session_id = None if pd.isna(session_label) else str(session_label)
    label = subject_id if session_id is None else f"{subject_id}/{session_id}"
    # Reassigned below once the resampling grid fixes the rate, so a local.
    fs = settings.fs

    time = signal.pop("time")
    accel = signal.pop("accel")
    # Optional channel (_session_signal): every stage below takes
    # `temperature=None` -- see extract_epochs' Notes.
    temperature = signal.pop("temperature")
    n_samples = int(len(time))

    # Step 2: raw-signal plausibility QC. Runs on the signal as read --
    # before calibration rescales it and before resampling re-grids it --
    # so a flagged sample points at the recording, not at something this
    # pipeline did to it. Measurement only: nothing is dropped or fixed here.
    # Its temperature count is a FAULT indicator, so it keeps the device-case
    # range whatever range temp_avg takes: a skin sensor off the wrist reads
    # the room, which is no fault of the sensor.
    qc_report = _raw_signal_qc(
        time,
        accel,
        temperature,
        metadata=metadata,
        accel_magnitude_max_g=settings.accel_magnitude_max_g,
        temperature_range_c=DEFAULT_TEMPERATURE_RANGE_C,
    )

    # Step 3: resample onto a true uniform clock grid (resampling.py), unless
    # disabled. The device's real sampling interval wanders, and every skdh
    # stage below indexes by sample position assuming a uniform axis.
    resample_provenance = None
    if settings.resample_hz is not None:
        # "nominal" is THIS session's configured rate, never a subject-wide
        # one: a person's deployments may be configured differently, and each
        # is re-gridded at its own nominal rate, as its adapter gives it (stated
        # by the session's files, or inferred from them on the EmbracePlus).
        target_hz = (
            metadata["sampling_frequency_by_session"].get(session_id)
            if settings.resample_hz == RESAMPLE_NOMINAL
            else float(settings.resample_hz)
        )
        if target_hz is None:
            raise ValueError(
                f"{label}: resample_hz='{RESAMPLE_NOMINAL}' needs this session's "
                "nominal sampling rate, and the adapter declares none for it in "
                "sampling_frequency_by_session -- pass an explicit resample_hz, or "
                "resample_hz=None to skip resampling"
            )
        target_hz = float(target_hz)
        regridded = resampling.resample_to_uniform(
            time, accel, temperature, target_hz=target_hz
        )
        time, accel, temperature = (
            regridded["time"],
            regridded["accel"],
            regridded["temperature"],
        )
        resample_provenance = regridded["provenance"]
        del regridded
        # The signal now sits on an exact grid, so stop letting each skdh
        # stage re-infer fs from timestamps (the wear detectors infer it from
        # a local 4000-sample window, which is exactly what a drifting rate
        # makes unreliable).
        fs = target_hz if fs is None else fs

    # Step 4: van Hees autocalibration (calibration.py) -- corrects small
    # per-axis offset/scale errors using periods of apparent stillness. Its
    # temperature term models the SENSOR's own temperature (van Hees et al.
    # 2014), so a pathway whose channel is skin temperature declares
    # metadata["temperature_kind"] = "skin" and is calibrated without it; a
    # pathway declaring nothing keeps the channel.
    # Device knowledge from the adapter, never keyed on
    # skin_temperature_range_c, which is a QC band the user sets.
    calib = calibration.calibrate(
        time,
        accel,
        temperature=calibration.temperature_for_calibration(
            temperature, metadata.get("temperature_kind")
        ),
        fs=fs,
        **(settings.calibration_kwargs or {}),
    )
    # Clipped, stuck and flat windows (axis_checks.py), counted on the signal
    # the calibration was given, in its windows and under its settings.
    # Reported only: no row and no flag is changed by them.
    axis_qc = axis_checks.axis_report(
        accel,
        fs=calib["fs"],
        accel_range_g=metadata.get("accel_range_g"),
        sd_criteria=calib["sd_criteria"],
        gravity_band_g=calib["gravity_band_g"],
    )
    # The calibrated signal, or the same one where no fit was applied; the
    # uncalibrated signal is not read again, so this lets it go.
    accel = calib.pop("accel")
    # A session shorter than the wear method's window cannot be judged, and the
    # library refuses it, which would fail the whole participant: it is set
    # aside instead (extract_epochs), as a session DETACH cannot read is.
    # Checked here, on the signal and at the rate the wear step would be given,
    # so that only a session the library refuses is set aside.
    short = _shorter_than_wear_window(time, fs, settings)
    if short is not None:
        raise _SetAside(_WEAR_WINDOW_CAUSES[settings.wear_method], short)
    # Step 5: non-wear detection + gap-fill (nonwear.py) -- flags device-off-
    # body periods, then fills any timing gaps so downstream index-based
    # skdh algorithms see a continuous series (fill samples marked unworn).
    processed = nonwear.process(
        time,
        accel,
        temperature,
        fs=fs,
        method=settings.wear_method,
        wear_kwargs=settings.wear_kwargs,
        fill_values=settings.fill_values,
    )
    if settings.wear_method == "detach" and not processed["wear_flag"].any():
        # Recorded as not worn, and said: DETACH can be wrong here.
        warnings.warn(f"{label}: {DETACH_FOUND_NO_WEAR}.", UserWarning, stacklevel=2)
    # Every stage from here reads the gap-filled arrays, so the ones before the
    # fill go (where there was no gap to fill, they are the same arrays).
    del time, accel, temperature

    # Step 6: bin the calibrated, gap-filled signal into fixed-length epochs
    # (epoching.py), computing ENMO/MAD inline while grouping. The samples the
    # fill wrote are left out of ENMO/MAD (`filled`), so a hole's epochs have
    # no movement value rather than a device at rest; the sleep step below
    # still reads the filled signal, which its index arithmetic needs.
    epochs = epoching.epoch_raw_signal(
        processed["time"],
        processed["accel"],
        processed["wear_flag"],
        filled=processed[nonwear.FILLED_STREAM],
        participant_id=participant_id,
        session_id=session_id,
        source=source,
        epoch_length_s=settings.epoch_length_s,
        metrics=settings.metrics,
        # The gap-filled temperature, not the pre-fill one: `fill_gaps` writes
        # 0.0 degC at synthetic samples, which is outside `temperature_range_c`,
        # so epoching excludes them from `temp_avg` without needing to know
        # which samples were synthetic. `None` for a device recording none.
        temperature=processed["temperature"],
        temperature_range_c=settings.temperature_range_c,
        min_temperature_coverage=settings.min_temperature_coverage,
    )
    # The wear cross-check compares wear_flag with the temperature, and its
    # evidence is the epoch called worn that reads off the wrist: under a skin
    # range temp_avg is missing in exactly those epochs. So it reads an epoch
    # temperature of its own, under the device-case range, by the same rule
    # and on the same grid; an internal value, no column. Computed only when
    # the check runs and the two ranges differ.
    wear_check_temperature = None
    if (
        settings.skin_temperature_range_c is not None
        and processed["temperature"] is not None
        and settings.temperature_range_c != DEFAULT_TEMPERATURE_RANGE_C
    ):
        wear_check_temperature = epoching.epoch_raw_signal(
            processed["time"],
            processed["accel"],
            processed["wear_flag"],
            participant_id=participant_id,
            session_id=session_id,
            source=source,
            epoch_length_s=settings.epoch_length_s,
            metrics=("enmo",),
            temperature=processed["temperature"],
            temperature_range_c=DEFAULT_TEMPERATURE_RANGE_C,
            min_temperature_coverage=settings.min_temperature_coverage,
        ).set_index("timestamp")["temp_avg"]

    # Step 7: HDCZA sleep-period detection + per-minute Cole-Kripke
    # classification (sleep_window.py) -- runs on the same post-nonwear raw
    # signal as step 6, independently of the epoch table just built.
    sleep_result = sleep_window.detect_sleep(
        processed["time"],
        processed["accel"],
        processed["wear_flag"],
        temperature=processed["temperature"],
        fs=fs,
        day_window=settings.day_window,
        sleep_kwargs=settings.sleep_kwargs,
    )
    # The last reads of the raw signal; nothing after this needs it.
    wear_fraction = float(np.mean(processed["wear_flag"]))
    wear_fraction_recorded = processed["wear_fraction_recorded"]
    del processed
    # Step 8: join step 7's per-night/per-minute sleep output onto step 6's
    # epoch grid (staging.py), populating the canonical `sleep_stage` column.
    # This MUST happen inside the session loop: staging joins on `day_n`, which
    # skdh numbers from 1 within each call, so a concatenated `nightly` would
    # have several rows claiming day 1.
    n_nightly_rows = int(len(sleep_result["nightly"]))
    if n_nightly_rows == 0:
        # skdh examined no day window (none reached `min_day_hours`): every
        # epoch of this session gets sleep_stage <NA>, the session's other
        # channels are kept, and the count reaches the QC. Warned rather than
        # raised -- raising would cost the participant's every deployment.
        warnings.warn(
            f"{label}: HDCZA found no day window long enough to analyse (6 hours by default), "
            "so this session has no detected night and every epoch's sleep_stage "
            "is empty; its other channels are kept.",
            UserWarning,
            stacklevel=2,
        )
    epochs = staging.stage_sleep(
        epochs, sleep_result["nightly"], sleep_result["minute_sleep"]
    )

    # Step 8b: the other modalities, each on its own native axis, epoched onto
    # the SAME calendar-aligned grid and left-joined onto the accelerometer's
    # epochs. Left, not outer: the accelerometer is the spine -- it is what
    # carries wear_flag, sleep_stage and n_samples, and an outer join would
    # emit rows with no wear verdict and no sleep stage that nonetheless look
    # like epochs. Rows a modality covers and the accelerometer does not are
    # dropped and COUNTED, never silently discarded.
    modality_qc: dict = {}
    modality_extras: dict = {}
    for name, modality_chunk in (extra_chunks or {}).items():
        if modality_chunk.empty:
            # This deployment recorded no samples of the stream (an E4 export
            # with a header-only or missing EDA.csv, say), whether others of
            # the same participant did or not. The channels stay null for this
            # session -- which already means "this modality did not cover this
            # epoch" -- and the QC says so, with the reason the adapter gives
            # (rawsignal.NO_SAMPLE_REASONS_KEY; no samples where it gives
            # none). One empty file costs neither the other sessions' stream
            # nor any deployment's accelerometer output.
            reason = _no_sample_reason(metadata, session_id, name)
            modality_qc[name] = {
                "skipped": f"{reason} in this session",
                "skipped_reason": reason,
                "n_samples": 0,
                "epochs_unmatched": 0,
            }
            modality_extras[name] = {}
            continue
        kwargs = dict(
            {
                rawsignal.MODALITY_EDA: settings.eda_kwargs,
                rawsignal.MODALITY_BVP: settings.bvp_kwargs,
            }[name]
            or {}
        )
        # The sleep windows step 7 just detected, handed to BVP so it can
        # summarise nocturnal PRV over them (sensors/bvp/prv.py). Passed here
        # rather than plumbed through the caller because this is the only scope
        # where the beat train and the night boundaries are both live -- and it
        # is why PRV costs no second pass over the signal.
        if name == rawsignal.MODALITY_BVP and kwargs.pop("compute_prv", True):
            kwargs["sleep_windows"] = sleep_result["nightly"]
        epochs, report, extras = _join_modality(
            epochs,
            modality_chunk,
            modality=name,
            label=label,
            epoch_length_s=settings.epoch_length_s,
            kwargs=kwargs,
        )
        modality_qc[name] = report
        modality_extras[name] = extras

    # Stamped after staging has consumed `day_n`, so that a downstream caller
    # joining the concatenated frames on `day_n` alone is visibly under-keyed
    # rather than quietly wrong. `aggregate_sleep_episodes` joins on
    # `night_date` and is unaffected.
    nightly = sleep_result["nightly"].copy()
    minute_sleep = sleep_result["minute_sleep"].copy()

    # Per-night PRV joins onto `nightly` here, so it reaches
    # `aggregate_sleep_episodes` by the route every other per-night value takes.
    # Merged on `night_date` rather than positionally: BVP is summarised over
    # the windows this same `nightly` supplied, so the keys agree by
    # construction, and saying so makes a future reordering harmless.
    prv_nights = modality_extras.get(rawsignal.MODALITY_BVP, {}).get("nights")
    if prv_nights is not None and not prv_nights.empty:
        nightly = nightly.merge(prv_nights, on="night_date", how="left", validate="1:1")
    for frame in (nightly, minute_sleep):
        frame[rawsignal.SESSION_COLUMN] = pd.array(
            [session_id] * len(frame), dtype="string"
        )

    return {
        "session_id": session_id,
        "n_samples": n_samples,
        "fs": fs,
        # The session's nominal rate, the rate the device was set to record at
        # (the adapter's sampling_frequency_by_session), whatever grid `fs` is:
        # under resample_hz=None there is no grid, under a number another one.
        "device_fs": _declared_rate(metadata, session_id),
        # Outside `qc`: a per-session dict, None where no fit was applied or
        # rejected, has no honest subject-level reduction (`_reduce` would
        # turn one rejected session among several into None, reading as none
        # rejected).
        "calibration_applied_fit": calib["applied_fit"],
        "calibration_rejected_fit": calib["rejected_fit"],
        # Why the fit was rejected (calibration.REJECTED_REASONS), or None.
        "calibration_rejected_reason": calib["rejected_reason"],
        # What the last fit read (hours, still windows, error before and
        # after); every value None where no fit was attempted.
        "calibration_fit_report": calib["fit_report"]
        or dict.fromkeys(calibration.FIT_REPORT_KEYS),
        "epochs": epochs,
        "nightly": nightly,
        "minute_sleep": minute_sleep,
        "resampling": resample_provenance,
        "qc": {
            **qc_report,
            # The range temp_avg averaged under (temperature_range_c, resolved
            # from the adapter's temperature_kind unless given), beside the
            # fault check's own `temperature_range_c`; None with no channel.
            "temp_avg_range_c": (
                None if qc_report["temperature_range_c"] is None
                else list(settings.temperature_range_c)
            ),
            # Post-processing summaries, from stages whose own quality
            # signals were previously computed and dropped on the floor.
            #
            # TWO denominators, stated rather than left implicit.
            # `wear_fraction` is over the gap-FILLED
            # series -- every synthetic sample `fill_gaps` wrote counts as
            # unworn, so a recording with a long timing gap reads lower here
            # than its wearer deserves. `wear_fraction_recorded` is over the
            # samples the device actually recorded, before the fill. They
            # coincide when there was no gap. Neither replaces the other:
            # the first says how much of the *span* is usable, the second
            # how much of the *data*.
            "wear_fraction": wear_fraction,
            "wear_fraction_recorded": wear_fraction_recorded,
            # A fit was APPLIED. A fit attempted and rejected is
            # calibrated False with calibration_rejected True, its coefficients
            # kept per session outside `qc`.
            "calibrated": bool(calib["calibrated"]),
            # Whether the applied fit met the target (an error below 0.01 g and
            # below the error before): False for a last fit applied above it
            # (calibration.APPLY_FIT_ABOVE_TARGET), None where no fit was
            # applied, `apply=False` included.
            "calibration_target_met": calib["target_met"] if calib["calibrated"] else None,
            "calibration_rejected": calib["rejected_fit"] is not None,
            # Whether the fit was given a temperature channel: False on a
            # skin-temperature pathway or a device recording none.
            "calibration_temperature_term": bool(calib["temperature_term"]),
            # Day windows HDCZA examined in this session; 0 means no night could
            # be detected and every sleep_stage here is <NA>.
            "n_nightly_rows": n_nightly_rows,
            # The accelerometer's wear verdict against the skin, where the
            # caller has declared the channel is skin. None throughout when it
            # has not (see extract_epochs).
            # None throughout for a session without temperature, as for a
            # check that did not run: nothing was there to compare.
            **_wear_temperature_counts(
                epochs,
                settings.skin_temperature_range_c if qc_report["has_temperature"] else None,
                temperature=wear_check_temperature,
            ),
            # The still windows the calibration fit was given, by vector
            # magnitude, the gains a fit was allowed, and whether a last fit
            # that did not meet the target was applied: they decide the
            # corrected values and no runner asks for them, so they are
            # recorded here. None: no band, no bound.
            "calibration_gravity_band_g": calib["gravity_band_g"],
            "calibration_max_gain_difference": calib["max_gain_difference"],
            "calibration_apply_fit_above_target": calib["apply_fit_above_target"],
            # Clipped, stuck and flat windows: counted, never acted on.
            **axis_qc,
        },
        # Deliberately OUTSIDE `qc`, which `_aggregate_sessions` rolls up field
        # by field into one subject-level dict. These reports are nested and
        # per-modality, and there is no honest scalar reduction of them: a
        # subject's four sessions can have four different EDA valid fractions
        # and four different segment counts, and averaging the nesting away
        # would invent a number nothing measured. They ride per session in
        # provenance["sessions"] instead, where the caller can summarise them
        # however its own report needs.
        "modalities": modality_qc,
    }


#: Which module epochs each non-accelerometer modality, and what its per-session
#: entry point is called. Resolved lazily inside :func:`_join_modality` so that
#: importing this module never pulls NeuroKit2 in for a caller who only wants
#: the accelerometer path (per-cohort optional dependencies).
_MODALITY_MODULES = {
    rawsignal.MODALITY_EDA: "riseup.preprocessing.sensors.eda",
    rawsignal.MODALITY_BVP: "riseup.preprocessing.sensors.bvp",
}


def _join_modality(
    epochs: pd.DataFrame,
    chunk: pd.DataFrame,
    *,
    modality: str,
    label: str,
    epoch_length_s: int,
    kwargs: dict,
) -> tuple[pd.DataFrame, dict, dict]:
    """Epoch one extra modality and left-join it onto the accelerometer epochs.

    The modality's own pipeline returns a frame keyed by ``timestamp``, built
    with the same ``pd.Grouper`` frequency as :func:`epoching.epoch_raw_signal`,
    so the bins are identically calendar-aligned and the join is exact rather
    than approximate. Columns it returns overwrite the null placeholders
    ``epoch_raw_signal`` wrote.

    Returns
    -------
    tuple of (pd.DataFrame, dict, dict)
        The widened epoch table; the modality's QC report with
        ``epochs_unmatched`` added -- the count of epochs this modality covered
        that the accelerometer did not, which are dropped by the left join (on
        E4 a handful at a session's edges; a large number means the two streams
        disagree about when the deployment happened, worth seeing rather than
        absorbing); and **whatever else the modality returned**.

    The third element is deliberately generic -- every key that is neither
    ``epochs`` nor ``qc``, passed through untouched. ``sensors/bvp/`` uses it to
    hand back per-night PRV, which is interval-grain and has no business on an
    epoch table; a future modality with its own non-epoch output needs no change
    here. Keeping the knowledge of *what* those artefacts mean in the caller is
    what stops this function growing a modality-specific branch.
    """
    module = importlib.import_module(_MODALITY_MODULES[modality])
    result = module.epoch_session(chunk, epoch_length_s=epoch_length_s, label=label, **kwargs)
    produced, report = result["epochs"], dict(result["qc"])

    extras = {k: v for k, v in result.items() if k not in ("epochs", "qc")}

    if produced.empty:
        report["epochs_unmatched"] = 0
        return epochs, report, extras

    report["epochs_unmatched"] = int(
        (~produced["timestamp"].isin(epochs["timestamp"])).sum()
    )

    columns = [c for c in produced.columns if c != "timestamp"]
    suffix = "__from_modality"
    # `validate="m:1"`: a modality frame is built with `pd.Grouper`, so a
    # duplicated `timestamp` cannot arise from the two pipelines that exist --
    # but a future one that returned duplicates would fan the epoch table out
    # here and fail the uniqueness gate several stages later, naming the
    # symptom rather than this join.
    merged = epochs.merge(
        produced[["timestamp", *columns]],
        on="timestamp",
        how="left",
        suffixes=("", suffix),
        validate="m:1",
    )
    for column in columns:
        # The placeholder written by epoch_raw_signal is all-null by
        # construction, so this is an assignment rather than a coalesce -- and
        # writing it as one keeps "this modality did not cover this epoch"
        # rendered as null rather than as a stale zero.
        incoming = f"{column}{suffix}"
        if incoming in merged.columns:
            merged[column] = merged[incoming]
            merged = merged.drop(columns=[incoming])
    return merged, report, extras


#: The epoch length ``extract_epochs`` uses when none is given, read from its signature so the default has one
#: definition: ``extract_canonical_tables`` checks ``aggregate_to`` against it before calling it.
_EXTRACT_EPOCHS_EPOCH_LENGTH_S: int = inspect.signature(extract_epochs).parameters["epoch_length_s"].default


def extract_canonical_tables(
    data_root,
    subject_id: str,
    *,
    participant_id: str,
    dataset: str,
    signal_column: str | None = None,
    min_wear_fraction_per_hour: float,
    min_valid_hours_per_day: int,
    aggregate_to: int | None,
    **epoch_kwargs,
) -> dict:
    """Process one participant's raw recordings into their canonical tables.

    This is the whole preprocessing of one participant, in memory. It reads the
    participant's device files from the dataset folder, runs the sensor
    pipelines over each of their sessions (a *session* is one deployment of a
    device on the participant), and returns their ``epochs``, ``intervals`` and
    ``daily`` tables with a record of what was done. Nothing is written.

    The commands that build a study from raw recordings
    (``python -m riseup.run.axivity``, ``riseup.run.e4`` and
    ``riseup.run.eplus``) call this function once for each participant and
    write what it returns. Call it yourself to try settings on one participant
    before building a whole study, or to look at a participant's tables
    without changing the dataset folder. Its defaults are those of the
    pipeline steps, and the commands change some of them: to get what a
    command builds, pass the settings that the command passes (see Notes).

    Each session goes through the accelerometer pipeline. The signal is placed
    on an even time grid; its calibration is corrected from the moments the
    device lay still (van Hees et al. 2014); the periods in which the device
    was not worn are detected from movement (van Hees et al. 2013); movement
    is summarised in each *epoch*, the fixed slice of time that one row
    summarises, as ENMO, the Euclidean norm minus one (van Hees et al. 2013),
    and MAD, the mean amplitude deviation (Vähä-Ypyä et al. 2015); each
    night's sleep period is found with the HDCZA algorithm (van Hees et al.
    2018), and each of its minutes is scored asleep or awake by the
    Cole–Kripke algorithm (Cole et al. 1992), then corrected by Webster's
    rescoring rules (Webster et al. 1982). Skin conductance and the pulse
    signal, when ``sensors`` asks for them, are summarised onto the same
    epochs. The sessions are then put together, the nights summarised into
    ``intervals`` and the days into ``daily``. Each step has its own function,
    listed under See Also, whose card gives the method, the library that runs
    it and its settings. Two steps have none: the detection of non-wear and
    the filling of gaps in a recording, whose settings are ``wear_method``,
    ``wear_kwargs`` and ``fill_values`` below.

    Parameters
    ----------
    data_root : str or pathlib.Path
        The dataset folder: the one holding ``dataset_description.json`` and,
        under ``sourcedata/``, the participants' device files, laid out as the
        device's command expects.
    subject_id : str
        The participant to process, by the label the device's command knows
        them by, such as ``"sub-001"``.
    participant_id : str
        The identifier written in the ``participant_id`` column of every
        table. The commands pass the same value as ``subject_id``.
    dataset : str
        The *adapter* to read the files with, that is, the code that knows one
        device's file format: ``"axivity"`` for Axivity ``.cwa`` recordings,
        ``"e4"`` for Empatica E4 exports or ``"eplus"`` for Empatica
        EmbracePlus files. An EmbracePlus folder must first be indexed, with
        ``riseup.run.eplus_materialize.build``.
    signal_column : str, optional
        Deprecated, and ignored: it has no effect, and will be removed in a
        later release. Giving it shows a ``FutureWarning`` and changes no
        table, because ``daily`` reads wear from ``wear_flag`` alone (see
        ``riseup.preprocessing.build_daily_table``). Leave it out.
    min_wear_fraction_per_hour : float
        A share from 0 to 1, used twice. In ``daily``, an hour counts in
        ``n_valid_hours`` when at least this share of its epochs was worn.
        With ``aggregate_to``, a longer epoch counts as worn when at least
        this share of it was. The commands use 0.5 by default. It is checked
        before anything is read, with or without ``aggregate_to``.
    min_valid_hours_per_day : int
        The hours of wear that a day needs to be a valid day in ``daily``. The
        commands use 16 by default, the default of the reference
        implementation GGIR, an open-source R package for processing
        accelerometer recordings. It must be a whole number from 1 to 24:
        ``daily`` has a row with no wear for each day between two sessions,
        which would count as valid at 0; above 24 no day could be valid; and
        ``daily`` records the value as a whole number on every row.
    aggregate_to : int or None
        Also return the epochs aggregated to this longer epoch length, in
        seconds: one of 60, 300, 900, 1800 and 3600, longer than
        ``epoch_length_s`` and a whole multiple of it, which is checked before
        anything is read. The aggregation is that
        of ``riseup.preprocessing.aggregate_epochs``, with ``enmo``,
        ``hr_avg`` and ``eda_scl_mean`` averaged over worn epochs only.
        ``None`` returns no aggregated table. The commands use 3600 by
        default.
    **epoch_kwargs
        The settings of the sensor pipelines, each optional and given by name.
        They are the parameters listed next.

    Other Parameters
    ----------------
    sensors : tuple of str, default ("accelerometer",)
        The sensor pipelines to run, from ``"accelerometer"``, ``"eda"`` (skin
        conductance) and ``"bvp"`` (the pulse signal). By default,
        ``("accelerometer",)``. ``"accelerometer"`` must always be among
        them: it makes the epochs, ``wear_flag`` and ``sleep_stage``, and the
        other two are summarised onto its epochs.
        ``"eda"`` fills the ``eda_*`` columns of ``epochs``; ``"bvp"`` fills
        ``hr_avg`` and ``bvp_quality_mean``, and each night's pulse rate
        variability in ``intervals``. Both need a device that records the
        signal and NeuroKit2 (``pip install "riseup[e4]"``), and they take
        much longer than the accelerometer alone. ``sensor``, a single name,
        is accepted in place of ``sensors``.
    source : str, optional
        The text written in the ``source`` column of every table, which names
        the rows' study and device. By default it is ``<Acronym>_<model>``,
        from the ``Acronym`` of the folder's ``dataset_description.json`` and
        the device model, such as ``"mystudy_E4"``.
    fetch_kwargs : dict, optional
        Settings for reading the device files, which depend on ``dataset``.
        By default none is passed, and each has the value given here.
        Every adapter takes ``progress`` (``True`` by default): show a
        progress bar over the sessions. ``"e4"`` and ``"eplus"`` take
        ``min_session_hours`` (0 by default): leave out the sessions shorter
        than this. ``"eplus"`` requires ``min_block_s``: the device stores
        each signal in blocks of about half an hour, and a block shorter than
        this many seconds is left out. ``"e4"`` and ``"eplus"`` read only the
        signals of the sensors asked for (and the temperature, with the
        accelerometer or skin conductance), unless ``streams`` names others.
    epoch_length_s : int, default 60
        The epoch length of the ``epochs`` table, in seconds: 1, 5, 10, 15, 30
        or 60. By default, 60. A session too short to fill one epoch is set
        aside (see ``wear_method``).
    metrics : str or tuple of str, default ("enmo", "mad")
        The measures of movement to compute: ``"enmo"``, ``"mad"`` or, by
        default, both. The column of a measure left out stays missing.
    resample_hz : float or str, default "nominal"
        The rate, in Hz, of the even time grid that each session's signal is
        placed on first. ``"nominal"``, the default, uses the session's nominal
        sampling rate, the rate the device was set to record at (an Axivity's
        or an E4's files state it; an EmbracePlus's is inferred from the rates
        its files give for each block); a number uses that rate for every
        session; ``None`` skips the step and keeps the recorded timestamps. See
        ``riseup.preprocessing.sensors.accelerometer.resample_to_uniform``.
    fs : float, optional
        The sampling rate, in Hz, that the later steps assume. By default it
        is the rate of the grid; with ``resample_hz=None``, each step works
        it out from the timestamps.
    calibration_kwargs : dict, optional
        Settings for ``riseup.preprocessing.sensors.accelerometer.calibrate``,
        named as its parameters are. By default, that function's own. The one
        most often needed is ``min_hours``, the hours of recording the first
        fit reads: 72 by default, as in every command. A shorter session is
        fitted on all its data if it holds at least 12 hours, and used
        uncalibrated, with a warning, if it does not.
    wear_method : str, default "accel_threshold"
        How the periods in which the device was not worn are detected.
        ``"accel_threshold"``, the default, judges from movement alone, with
        scikit-digital-health's ``AccelThresholdWearDetection``. ``"detach"``
        is DETACH (Vert et al. 2022), which also reads temperature: a session
        without temperature is set aside, named in a warning and in the
        quality record (``qc["sessions_set_aside"]``, with the cause), and the
        participant's other sessions are processed. A session shorter than
        the window its method judges wear over, which the library cannot
        judge, is set aside in the same way: 60 minutes under
        ``"accel_threshold"`` (its ``window_length``), five minutes under
        ``"detach"``. Under either, so is a session too short to fill one
        epoch, whose samples (their number times the mean interval between
        them) cover less than ``epoch_length_s`` seconds: no step could make a
        row from it. A session in which the method finds no worn stretch is
        kept, every epoch recorded as not worn; under ``"detach"`` a warning
        names it.
    wear_kwargs : dict, optional
        Settings for the scikit-digital-health detector that ``wear_method``
        selects (``AccelThresholdWearDetection`` or ``DETACH``), named as its
        parameters are. By default, the library's own.
    fill_values : dict, optional
        The values written where a recording has a gap in time, for
        scikit-digital-health's ``FillGaps``. By default a gap is filled with
        a device at rest (0, 0 and 1 *g* on its three axes) at 0 degrees
        Celsius, and marked as not worn. The gap is filled so that the sleep
        step reads a continuous signal; the samples written into it are not
        measurements, so they are left out of ``enmo`` and ``mad``, and an
        epoch filled throughout has both empty.
    day_window : tuple of int, default (12, 24)
        The window in which each night's sleep period is searched: the hour
        at which it starts (0 to 23) and its length in hours, which must be
        24. The default, ``(12, 24)``, searches from noon to noon.
    sleep_kwargs : dict, optional
        Further settings of the sleep step, for scikit-digital-health's
        ``Sleep``. By default, those of
        ``riseup.preprocessing.sensors.accelerometer.detect_sleep``.
    temperature_range_c : tuple of float, optional
        The temperatures, in degrees Celsius, that ``temp_avg`` averages; a
        sample outside them is left out. By default the range follows what
        the device's temperature sensor reads, as the adapter declares it:
        from 25 to 40 for a sensor that reads the skin (the E4 and the
        EmbracePlus), so that off the wrist, where the sensor reads the room,
        ``temp_avg`` is missing rather than the room's temperature; and from
        10 to 45 for one that reads the temperature of the device itself (the
        Axivity), or when the adapter does not say. The E4's range follows
        the range of valid values in Böttcher et al. (2022); taking it for
        the EmbracePlus, and the 10 to 45 of the Axivity, are RISE UP's own
        choices. A range given here is used instead. The quality checks
        count the samples outside 10 to 45 whatever this range is.
    min_temperature_coverage : float, default 0.5
        The share of an epoch's temperature samples that must be plausible
        for the epoch to have a ``temp_avg``. By default, 0.5.
    skin_temperature_range_c : tuple of float, optional
        For a device whose temperature sensor reads the skin, the range that
        means a worn wrist. When it is given, the quality checks count the
        epochs in which this range and ``wear_flag`` disagree; no table
        changes. By default no range is given and nothing is counted; the E4
        and EmbracePlus commands pass (30, 40) by default.
    accel_magnitude_max_g : float, optional
        The largest plausible acceleration, in *g*, for the quality checks'
        count of implausible samples. By default it is worked out from the
        accelerometer's range on each axis, as ``sqrt(3)`` times the range
        (every axis at its limit at once): an E4's ±2 *g*, which its files do
        not record, so the E4 adapter supplies it; the range an Axivity's file
        records; the range an EmbracePlus's files record. Without a range the
        count is not made. No table changes.
    eda_kwargs : dict, optional
        Settings for ``riseup.preprocessing.sensors.eda.epoch_session``, named
        as its parameters are: all but ``epoch_length_s`` and ``label``,
        which this function sets. By default, that function's own.
    bvp_kwargs : dict, optional
        Settings for ``riseup.preprocessing.sensors.bvp.epoch_session``, in
        the same way: by default, that function's own. It takes one more,
        ``compute_prv`` (``True`` by default): whether each night's pulse rate
        variability is computed.

    Returns
    -------
    dict
        The participant's tables and a record of the run:

        - ``"participant_id"``: the identifier, as given.
        - ``"epochs"``: the canonical ``epochs`` table at ``epoch_length_s``,
          one row for every epoch of every session. The accelerometer fills
          ``enmo``, ``mad``, ``temp_avg`` (where the device records
          temperature), ``wear_flag`` and ``sleep_stage``; the other sensors
          fill their columns when they are run; ``steps`` and
          ``n_valid_minutes`` stay missing.
        - ``"epochs_aggregated"``: the epochs aggregated to ``aggregate_to``
          by ``riseup.preprocessing.aggregate_epochs``, or ``None``. It has
          the columns of ``epochs``, but its ``mad`` and ``sleep_stage`` are
          missing and its ``n_valid_minutes`` holds each longer epoch's
          minutes worn.
        - ``"intervals"``: the canonical ``intervals`` table, one row for each
          night in which a sleep period was found.
        - ``"daily"``: the canonical ``daily`` table, as
          ``riseup.preprocessing.build_daily_table`` makes it: one row for
          each calendar day from the participant's first complete day to
          their last, the days between two sessions included. The day on
          which a session starts or stops part-way has no row.
        - ``"nightly"``: the sleep step's own table, from which ``intervals``
          is made: one row for each search window examined, with or without a
          sleep period. It is not a canonical table.
        - ``"provenance"``: a dictionary describing the run. It names the
          adapter (``dataset``) and the pipelines run (``sensors``), and
          gives the sampling rate used (``fs``, which is ``None`` where the
          sessions do not share one rate), the recordings' time zone
          (``timezone``), the number of sessions, how many of them were
          calibrated, and how many of those by a last fit that did not meet
          the calibration's target (``n_sessions``, ``n_sessions_calibrated``,
          ``n_sessions_calibrated_above_target``), and the
          quality checks of the raw signal, for the participant (``qc``) and
          for each session (``sessions``). A session without temperature has
          its temperature checks ``None``; the participant's are those of the
          sessions with one, with ``n_sessions_without_temperature`` the
          number without, and ``sessions_set_aside`` the sessions set aside,
          each with the cause: under any wear method a session too short to
          fill one epoch or shorter than the method's window, and under
          ``wear_method="detach"`` one without temperature. The commands save
          it in the
          participant's *quality record*, the file of checks that a build
          keeps for each participant.

        The fourth canonical table, ``coverage``, is not returned. It is
        derived from ``epochs`` when the tables are written
        (``riseup.preprocessing.write_canonical_tables``).

    Raises
    ------
    ValueError
        For an argument or a recording that cannot be used. Every setting
        whose value is refused whatever the recording is checked before any
        file is read; only what depends on the recording waits for it:

        - Before any file is read: if ``min_valid_hours_per_day`` is 0 or
          below, above 24 or not a whole number; if
          ``min_wear_fraction_per_hour`` is below 0 or above 1; if
          ``aggregate_to`` is not one of its lengths, or is not longer than
          ``epoch_length_s`` (60 by default) and a whole multiple of it; if
          ``dataset`` is not one of the three adapters; if ``sensors``
          leaves out ``"accelerometer"``, repeats a name, or is given
          together with ``sensor``; if ``epoch_length_s``, ``metrics``,
          ``wear_method``, ``day_window``, ``temperature_range_c``,
          ``skin_temperature_range_c``, ``accel_magnitude_max_g`` or
          ``min_temperature_coverage`` has a value that is not allowed; if
          ``resample_hz`` is not ``"nominal"``, ``None`` or a rate above 0;
          or if a value in ``calibration_kwargs``, ``wear_kwargs``,
          ``sleep_kwargs``, or, for a sensor ``sensors`` asks for,
          ``eda_kwargs`` or ``bvp_kwargs``, is one its step refuses (each
          step's own check is called on the values it will be given).
        - While the files are read, before any processing: if the participant
          has no usable session, or a recording's files are not as the
          adapter expects; if ``sensors`` asks for a signal that none of the
          participant's sessions recorded; or if no ``source`` is given and
          the folder declares no ``Acronym``.
        - Once a session is read, before it is processed: if
          ``resample_hz`` is ``"nominal"`` for a session whose adapter gives no
          nominal sampling rate, or a rule that needs the session's sampling rate
          refuses it (a skin conductance ``max_gap_s`` below one sampling
          interval once stretched by 0.5 %, for one).
    riseup.preprocessing.ParticipantRefused
        If the adapter recognises the recordings and declines them by rule:
        an E4 session that spans the end of daylight saving time, when the
        local clock repeats an hour, or an EmbracePlus participant whose
        every session was refused; before any processing, a participant
        every session of which is set aside, each too short to fill one epoch
        or, with ``wear_method="detach"``, without a temperature; and, during
        processing, a participant every session of which is set aside,
        shorter than the wear method's window (60 minutes under
        ``"accel_threshold"``, five under ``"detach"``) or for one of the
        causes before. It is a subclass
        of ``ValueError``; the commands record such a participant as refused
        and go on.
    riseup.preprocessing.SchemaError
        If the epochs produced do not conform to the canonical schema, as
        when two sessions of the participant cover the same time. It is a
        subclass of ``ValueError``.
    FileNotFoundError
        If the folder has no ``sourcedata/``, or lacks a file the adapter
        needs: the participant's recordings, the participants file of an E4
        dataset, or the index of an EmbracePlus one.
    NotImplementedError
        If ``sensors`` names a sensor other than the three above.
    TypeError
        Before any file is read: if a setting's name is not one that this
        function takes; if ``fetch_kwargs`` holds a name that the adapter
        does not take or, for ``dataset="eplus"``, holds no ``min_block_s``;
        if a number is not a number (``min_wear_fraction_per_hour`` given as
        ``True`` or ``False`` included), a flag not ``True`` or ``False``, or
        a range not a sequence; or if ``calibration_kwargs``, ``wear_kwargs``,
        ``sleep_kwargs``, or, for a sensor ``sensors`` asks for,
        ``eda_kwargs`` or ``bvp_kwargs``, is not a dict, or holds a name that
        its step does not take or that this function sets itself.
    ImportError
        If ``"eda"`` or ``"bvp"`` is asked for and NeuroKit2 is not
        installed, which is found during processing, when that sensor's step
        first runs; or if ``dataset="eplus"`` is used without its extra
        (``pip install "riseup[eplus]"``).

    Warns
    -----
    FutureWarning
        If ``signal_column`` is given: it has no effect and will be removed.
    UserWarning
        When ``aggregate_to`` is given and ``mad`` was computed: ``mad`` is
        not carried to the aggregated table, so a call with the default
        ``metrics`` always warns (see
        ``riseup.preprocessing.aggregate_epochs``). When a session is shorter
        than the calibration needs, or the last calibration fitted to it is
        rejected: the session is used as recorded. When a session's last
        calibration fit is applied though it did not meet the target. When no
        search window of a
        session holds the recording that the sleep step needs (6 hours by
        default), so that the session has no night and no ``sleep_stage``.
        When ``wear_method="detach"`` finds no time worn in a session, which is
        then recorded as not worn throughout: DETACH ends a period of non-wear
        only on temperature, so a session that begins with the device still, in
        a cool place, can read this way although it was worn.
        When the adapter leaves something out: a signal of which a session's
        files hold no sample, a temperature channel that only some of the
        sessions recorded, or EmbracePlus sessions that it refuses.

    See Also
    --------
    - ``riseup.run.axivity.build``: build and write the tables of a whole
      study of Axivity recordings; it calls this function for each
      participant.
    - ``riseup.run.e4.build``: the same for Empatica E4 exports.
    - ``riseup.run.eplus.build``: the same for Empatica EmbracePlus files.
    - ``riseup.preprocessing.write_canonical_tables``: write tables to a
      dataset folder.
    - ``riseup.preprocessing.build_daily_table``: makes ``daily``.
    - ``riseup.preprocessing.aggregate_epochs``: makes the aggregated epochs.
    - ``riseup.preprocessing.sensors.accelerometer.resample_to_uniform``:
      places the signal on an even time grid.
    - ``riseup.preprocessing.sensors.accelerometer.calibrate``: corrects the
      calibration.
    - ``riseup.preprocessing.sensors.accelerometer.epoch_raw_signal``:
      summarises movement in epochs.
    - ``riseup.preprocessing.sensors.accelerometer.detect_sleep``: finds the
      sleep periods and scores their minutes.
    - ``riseup.preprocessing.sensors.accelerometer.aggregate_sleep_episodes``:
      makes ``intervals``.
    - ``riseup.preprocessing.sensors.eda.epoch_session``: the skin
      conductance pipeline of one session.
    - ``riseup.preprocessing.sensors.bvp.epoch_session``: the pulse pipeline
      of one session.

    Notes
    -----
    The defaults here are those of the pipelines, and the commands change
    some of them. By default, the E4 and EmbracePlus commands run all three
    sensors and leave out sessions shorter than 6 hours; the Axivity command
    keeps the defaults here. To get what a command builds, pass what it
    passes, as the example does.

    Each session is processed on its own, so the calibration, wear and sleep
    of one session never depend on another.

    The quality checks are reported and remove nothing: a session that was
    not calibrated, or whose signal looks implausible, still gives its rows,
    and ``provenance`` says what was found.

    Examples
    --------
    The example uses a demo dataset of four invented people, each with one
    41-hour session of Empatica E4 files, and the tables the E4 command built
    from their accelerometer. Make both first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    python -m riseup.run.e4 --data-root riseup-demo-sessions --sensors accelerometer
    ```

    One participant, with the accelerometer alone and the E4 command's
    settings. The call shows a progress bar and warns that ``mad`` is not
    carried to the hourly table:

    >>> from riseup.preprocessing import extract_canonical_tables
    >>> tables = extract_canonical_tables(
    ...     "riseup-demo-sessions",
    ...     "sub-demo-001",
    ...     participant_id="sub-demo-001",
    ...     dataset="e4",
    ...     min_wear_fraction_per_hour=0.5,
    ...     min_valid_hours_per_day=16,
    ...     aggregate_to=3600,
    ...     fetch_kwargs={"min_session_hours": 6},
    ... )
    >>> sorted(tables)
    ['daily', 'epochs', 'epochs_aggregated', 'intervals', 'nightly', 'participant_id', 'provenance']
    >>> {name: tables[name].shape for name in ("epochs", "epochs_aggregated", "intervals", "daily")}
    {'epochs': (2460, 18), 'epochs_aggregated': (41, 18), 'intervals': (2, 25), 'daily': (1, 11)}

    The minute epochs around the start of the first night's sleep:

    >>> tables["epochs"][["timestamp", "enmo", "wear_flag", "sleep_stage"]].iloc[253:256].round(3)
                  timestamp   enmo  wear_flag sleep_stage
    253 2025-02-04 00:13:00  0.013       True        wake
    254 2025-02-04 00:14:00  0.005       True      asleep
    255 2025-02-04 00:15:00  0.011       True      asleep

    The two nights and the one complete day:

    >>> tables["intervals"][["night_date", "sleep_onset", "TST", "night_qc_pass"]]
      night_date         sleep_onset    TST  night_qc_pass
    0 2025-02-03 2025-02-04 00:14:15  437.0           True
    1 2025-02-04 2025-02-04 23:29:15  501.0           True
    >>> tables["daily"][["date", "wear_minutes", "n_valid_hours", "is_valid_day"]]
            date  wear_minutes  n_valid_hours  is_valid_day
    0 2025-02-04        1320.0             22          True

    What was done:

    >>> record = tables["provenance"]
    >>> record["sensors"], record["fs"], record["n_sessions"], record["n_sessions_calibrated"]
    (['accelerometer'], 32.0, 1, 1)

    These are the tables the command stored for this participant:

    >>> from riseup.preprocessing import read_canonical_tables
    >>> stored = read_canonical_tables(
    ...     "riseup-demo-sessions", epoch_length_s=60, participant_ids=["sub-demo-001"]
    ... )
    >>> all(tables[name].equals(stored[name]) for name in ("epochs", "intervals", "daily"))
    True
    """
    # extract_epochs, then the two tables built from its output and the optional
    # coarser epoch table: the assembly every raw-sensor runner performs, in one
    # place. `signal_column` changes no table under the daily table's pinned
    # "flag" wear rule (tables/daily.build_daily_table), so it is warned of and
    # not passed on. The settings of the two tables built here are refused first,
    # each by its own rule, so a value that the daily table or the aggregation
    # would refuse costs no processing: the day rule's minimum, the hour rule's
    # share (also without `aggregate_to`, since the daily table reads it), and the
    # coarser length against the epoch length extract_epochs will use.
    daily_table.warn_signal_column_deprecated(signal_column, function="extract_canonical_tables")
    daily_table.check_min_valid_hours_per_day(min_valid_hours_per_day)
    epoch_table.check_min_valid_fraction(min_wear_fraction_per_hour, name="min_wear_fraction_per_hour")
    if aggregate_to is not None:
        epoch_length_s = epoch_kwargs.get("epoch_length_s", _EXTRACT_EPOCHS_EPOCH_LENGTH_S)
        # An epoch length extract_epochs accepts is checked against here; any other is refused by
        # extract_epochs' own rule, which the target is not compared with first.
        if epoch_length_s in schema.ALLOWED_RAW_ACC_EPOCH_LENGTHS_S:
            epoch_table.validate_aggregation_lengths(epoch_length_s, aggregate_to, name="aggregate_to")
    result = extract_epochs(
        data_root, subject_id, participant_id=participant_id, dataset=dataset, **epoch_kwargs
    )
    epochs, nightly = result["epochs"], result["nightly"]
    intervals = features_sleep.aggregate_sleep_episodes(epochs, nightly)
    daily = daily_table.build_daily_table(
        epochs,
        min_wear_fraction_per_hour=min_wear_fraction_per_hour,
        min_valid_hours_per_day=min_valid_hours_per_day,
    )
    aggregated = None
    if aggregate_to is not None:
        # Downsampling is a named operation: MAD is dropped rather than averaged,
        # the body's channels are averaged over worn minutes, and the coarser
        # wear flag is the hour rule's, taken from the build's own setting.
        aggregated = epoch_table.aggregate_epochs(
            epochs,
            target_epoch_length_s=aggregate_to,
            worn_only_means=epoch_table.WORN_MEAN_CHANNELS,
            min_valid_fraction=min_wear_fraction_per_hour,
        )
    return {
        "participant_id": participant_id,
        "epochs": epochs,
        "epochs_aggregated": aggregated,
        "intervals": intervals,
        "daily": daily,
        "nightly": nightly,
        "provenance": result["provenance"],
    }


def extract_classical_features(
    epochs: pd.DataFrame,
    *,
    signal_column: str,
    length: int,
    step_size: int,
    max_gap_days: int,
    descriptive_gate: str,
    hourly_wear_rule: str,
    max_signal_value: float | None,
    respect_sessions: bool = True,
    deployment_regime: str | None = None,
    nightly: pd.DataFrame | None = None,
    # Imported, not re-declared: a second copy of these literals here would
    # be a duplicated default surface that can silently drift from
    # windowing/classical.py's own.
    min_wear_fraction_per_hour: float = DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
    min_valid_hours_per_day: int = DEFAULT_MIN_VALID_HOURS_PER_DAY,
    min_valid_days_per_window: int = DEFAULT_MIN_VALID_DAYS_PER_WINDOW,
    min_populated_profile_bins: int = DEFAULT_MIN_POPULATED_PROFILE_BINS,
    timezone: str | None = None,
    cosinor_transform: str,
) -> dict[str, pd.DataFrame]:
    """Compute one participant's windowed features from their epochs.

    A *feature*, here, is one number that summarises one signal over one
    window of whole days, for one person: the mean hourly step count over a
    week, say. This function takes one participant's ``epochs`` table (an
    *epoch* is the fixed slice of time, such as an hour, that one row
    summarises), cuts the recording into windows of ``length`` calendar days,
    a new one starting every ``step_size`` days, and summarises
    ``signal_column`` in each window in two families.

    The circadian measures describe the 24-hour rhythm of the window's hourly
    values, several of them through its *average day*: for each clock hour,
    the mean of that hour over the window's valid days on which it holds a
    value. A cosinor fit (Cornelissen 2014) fits a 24-hour cosine wave twice,
    to the average day and to the whole series of hours; its MESOR is the
    wave's mean level, its amplitude how far the wave rises above that level,
    and its acrophase, which RISE UP gives as a clock hour, the time of the
    wave's peak. Interdaily stability and intradaily variability (Witting et
    al. 1990) say how much of the hourly values' variation the time of day
    explains (IS) and how much the values jump from one hour to the next
    (IV). L5 and M10 are the means of the least active 5 consecutive hours
    and of the most active 10 consecutive hours of the average day (van
    Someren et al. 1996, pp. 261–262), and the relative amplitude (van
    Someren et al. 1999), RA, is the contrast between the two. The page
    *Circadian and descriptive features* defines each. The descriptive
    measures are the mean, the standard deviation (dividing by n - 1) and the
    coefficient of variation of the window's epochs. Beside each window's
    features come its quality checks: how many of its days and hours were
    valid, and whether its circadian measures can be used. Nothing is read
    from or written to a dataset folder.

    The command ``python -m riseup.run.windowing`` calls this function for
    each participant and signal, and writes what it returns into a *feature
    set*: the folder under the dataset folder's ``features/`` that holds one
    signal's features over windows of one length and step, read back with
    ``riseup.preprocessing.read_feature_tables``. The commands
    ``riseup.run.axivity``, ``riseup.run.e4`` and ``riseup.run.eplus`` do the
    same with ``--with-features``. Call it yourself to try settings on one
    participant before computing features for a whole study, or to compute
    them without writing them. Six settings have no default, here or in the
    command (``signal_column``, ``max_gap_days``, ``descriptive_gate``,
    ``hourly_wear_rule``, ``max_signal_value`` and ``cosinor_transform``),
    because each is a choice about the study that a default would make
    without anyone choosing it. ``length`` and ``step_size`` have none here
    either.

    A window never spans more than ``max_gap_days`` days in a row without an
    epoch, nor, by default, two sessions (a *session* is one deployment of a
    device on a participant). The recording is cut into stretches at such
    gaps and session boundaries; in each stretch the windows start on its
    first day and every ``step_size`` days after, and a window is kept only
    when it lies between the stretch's first and last complete calendar days.
    So no window holds the part-recorded first or last day of a stretch,
    whose mean would cover only the hours that happened to be recorded. A
    stretch shorter than ``length`` complete days gives no window.

    Parameters
    ----------
    epochs : pandas.DataFrame
        One participant's ``epochs`` table at one epoch length, as
        ``riseup.preprocessing.read_canonical_tables`` returns it; the order
        of its rows does not matter. The columns ``participant_id``,
        ``session_id``, ``timestamp``, ``epoch_length_s``, ``source``,
        ``wear_flag`` and ``signal_column`` are enough, so you can read just
        these with that function's ``columns``. The windowing command reads
        the hourly epochs unless told otherwise (``--epoch-length-s``).
    signal_column : str
        Which epoch column is summarised (``"steps"``, ``"hr_avg"``,
        ``"enmo"``, ...). It names the feature set the command writes and has
        no default, because a guessed column could summarise a different
        measurement altogether. ``"mad"`` is refused: it measures how much
        the movement varies about its own mean within each epoch, so a mean
        of it over many epochs would be another, smaller quantity under the
        same name.
    length : int
        The length of a window, in whole calendar days, from 1 to 28. The
        windowing command uses 7 unless told otherwise. A window shorter
        than ``min_valid_days_per_window`` cannot hold enough valid days, so
        below that every window reports its circadian measures as not
        applicable (``CIRCADIAN_NOT_APPLICABLE``) and keeps its descriptive
        ones.
    step_size : int
        The days from the start of one window to the start of the next, from
        1 to ``length``. The windowing command uses 1 unless told otherwise,
        which starts a window on every day; equal to ``length``, the windows
        do not overlap.
    max_gap_days : int
        The longest run of missing days a window may bridge, a missing day
        being one with no epoch at all; a window that would span a wider gap
        is not made at all. Choose it from the gaps between the study's
        recorded days: 1 for a wristband worn continuously that misses a
        charging day, 0 for a study whose sessions are months apart. A
        bridged day is not a valid day, so it counts against the window's
        circadian measures, and it gives the descriptive ones no epoch.
    descriptive_gate : {"worn", "observed"}
        Which epochs enter the mean, the standard deviation and the
        coefficient of variation. ``"worn"`` takes only epochs known to be
        worn; ``"observed"`` takes every epoch holding a value that is not
        known to be non-wear, so a device that cannot tell wear still gives a
        24-hour mean. The circadian measures are not affected.
    hourly_wear_rule : {"flag", "flag_or_signal"}
        How an hour's wear is decided for the circadian measures and the
        quality checks. ``"flag"`` uses the wear flag as given;
        ``"flag_or_signal"`` also counts an epoch with a positive reading as
        worn, even one the wear flag calls not worn, which is true of a step
        count (a step means the wrist moved) and not of a continuous signal
        such as acceleration or the pulse, so it is refused on any column but
        ``steps``. For a participant whose wear flag is missing on every
        epoch, ``"flag_or_signal"`` acts as ``"flag"``: their steps alone
        would count their waking hours as worn and none of their nights. Such
        a participant has no valid hour under either rule, so no circadian
        measures; ``descriptive_gate="observed"`` still gives them descriptive
        ones. A window's valid days are worked out from ``epochs`` by this
        rule, not read from the canonical ``daily`` table, which always uses
        ``"flag"``: under ``"flag_or_signal"`` they can differ from its
        ``is_valid_day``.
    max_signal_value : float or None
        A ceiling above which a value is taken as a failed measurement and
        set to missing (the epoch and its hour stay, counted in
        ``n_epochs_implausible``), or ``None`` for no ceiling. For hourly
        steps, choose a ceiling above what anyone can walk in an hour: one
        impossible hour can move a week's mean many-fold, and the quality
        checks, which measure coverage, cannot see it. The values are set to
        missing before anything is computed, so neither family uses them.
    respect_sessions : bool, default True
        Whether a session boundary breaks the recording, so that no window
        spans two sessions. With ``False`` a window may run on across a
        boundary when the gap there is within ``max_gap_days``, and its
        ``session_id`` is then missing. ``False`` is refused when
        ``deployment_regime`` is ``"episodic"``.
    deployment_regime : {"continuous", "episodic"} or None, default None
        How the study's devices were worn, as its
        ``dataset_description.json`` declares in ``DeploymentRegime``:
        ``"episodic"`` when each device is issued for a set wear period and
        returned, ``"continuous"`` when the participant keeps it throughout,
        however many sessions the recording is divided into. Its one use is
        to refuse ``respect_sessions=False`` in an episodic study, where the
        time between two sessions is a fact about the study's calendar, not
        about the person, and no window may bridge it. It changes no value.
        ``None`` declares none, and ``respect_sessions=False`` is then
        allowed.
    nightly : pandas.DataFrame or None, default None
        The same participant's nights, as
        ``riseup.preprocessing.extract_canonical_tables`` returns them
        (``"nightly"``). Given, the result also holds the nights as the
        ``intervals`` table does, made by
        ``riseup.preprocessing.sensors.accelerometer.aggregate_sleep_episodes``
        from ``nightly`` and the ``sleep_stage`` of ``epochs``, which the
        minute epochs hold and the hourly ones do not. Leave it out to
        compute features alone.
    min_wear_fraction_per_hour : float, default 0.5
        An hour counts towards the circadian measures when at least this
        share of its epochs whose wear is known are worn, by
        ``hourly_wear_rule``: half by default, RISE UP's own setting, not a
        published standard, chosen so that an hour in which the device was
        put on or taken off part-way can still count. A valid hour's value is
        the signal's mean over its worn epochs; an hour that is not valid has
        none. A share from 0 to 1. At 0 every hour counts, even one with no
        epoch or no worn epoch, which then has no value, except an hour whose
        every epoch's wear is unknown.
    min_valid_hours_per_day : int, default 16
        A day is valid when it holds at least this many hours of wear (its
        worn epochs times the epoch length; not a count of worn clock hours,
        which differs at epochs shorter than an hour): 16 by default, the
        default of ``includedaycrit`` in GGIR, an open-source R package for
        processing accelerometer recordings (its parameter documentation,
        version 3.4-0). GGIR's documentation gives no source for it and sets
        it for GGIR's own accelerometer analysis; RISE UP applies it
        unchanged to every device and signal. A day that is not valid gives
        the circadian measures none of its hours. It must be a whole number
        from 1 to 24: at 0 a day with no wear would be valid, and above 24 no
        day could be.
    min_valid_days_per_window : int, default 7
        A window gets circadian measures only when at least this many of its
        days are valid: 7 by default, RISE UP's own setting, which can be
        lowered, for a short pilot recording say, but never below 5: a lower
        value is refused, as RISE UP does not report circadian measures from
        fewer valid days. A window with fewer reports
        ``INSUFFICIENT_VALID_DAYS``.
    min_populated_profile_bins : int, default 16
        The window's average day (each clock hour's mean over the window's
        valid days on which it holds a value) must hold a value in at least
        this many of its 24 hours: 16 by default, a two-thirds share, RISE
        UP's own setting, chosen by analogy with the two thirds of valid data
        that GGIR requires in each day's waking time and in each sleep period
        for its circadian analysis (``includecrit.part6``, in the same
        documentation), a different quantity. It catches an hour that is
        missing on every day, such as a daily charging slot, which the
        valid-day rule cannot see. RISE UP applies it unchanged to every
        device and signal. A whole number from 1 to 24; a window with fewer
        reports ``INSUFFICIENT_PROFILE_BINS``.
    timezone : str or None, default None
        The recording's time zone, as an IANA name such as
        ``"Europe/London"``. Given, every window holding a day on which the
        clocks change for daylight saving fails its quality checks
        (``DST_TRANSITION``), since a 23- or 25-hour day shifts the clock
        hours the circadian measures rest on; its circadian measures are kept
        for inspection unless another check fails. ``None`` leaves the check
        not run: ``dst_affected`` is then false because nothing was checked,
        not because the window is known to be clean. For a recording read
        with ``riseup.preprocessing.extract_canonical_tables``, pass its
        ``provenance["timezone"]``.
    cosinor_transform : {"log1p", "log_mg_plus_1", "raw"}
        The transform applied to the values before the cosinor fits, and only
        there: ``"log1p"``, log(1 + x), for step counts; ``"log_mg_plus_1"``,
        log(1 + 1000x), for ``enmo`` in g; ``"raw"`` for none. ``"log1p"`` is
        allowed only on ``steps`` and ``"log_mg_plus_1"`` only on ``enmo``;
        ``"raw"`` on any column. The MESOR and the amplitude are then in the
        transformed units. It has no default, because the right transform
        depends on the column's unit.

    Returns
    -------
    dict
        Three entries:

        - ``"features"``: the windowed features, one row per window. A window
          is named by ``participant_id``, ``window_start`` and ``window_end``
          (the midnight that starts its first day and the one that ends its
          last); ``session_id`` names its session, and is missing where the
          window spans two (``respect_sessions=False``) or its epochs record
          none. The other columns hold
          the circadian measures (``cosinor_profile_*`` and
          ``cosinor_series_*``, ``IS``, ``IV``, ``L5``, ``L5_onset``, ``M10``,
          ``M10_onset``, ``RA``), the descriptive ones (``mean``, ``sd``,
          ``cv``), ``coverage_fraction``, ``cosinor_transform`` and
          ``source``: 25 columns.
        - ``"qc"``: the window quality checks, one row for each row of
          ``"features"``, named the same way: the thresholds applied, what was
          measured (the clock hours that count, by
          ``min_wear_fraction_per_hour``, and the valid days, by
          ``min_valid_hours_per_day``; the hours of the average day that hold
          a value; the epochs whose value ``max_signal_value`` set to missing;
          the days with a clock change) and the verdict,
          ``qc_pass`` and ``qc_fail_reasons``: 23 columns.
        - ``"sleep_episodes"``: the nights, one row each, as the ``intervals``
          table holds them, or ``None`` when ``nightly`` is not given.

        Every column of the two tables is described on the page *Circadian
        and descriptive features*. ``qc_pass`` is true when every check
        passed, and only then are the circadian measures to be used. A window
        that fails a check keeps its row in both tables, with its descriptive
        measures computed as for any other; its circadian measures are empty,
        unless a clock change is its only failure. A measure can also be
        empty in a window that passes, where the values give it nothing to
        compute, as when they never change. Both tables are empty, with their
        columns, when no window fits in ``epochs``.

    Raises
    ------
    ValueError
        For a setting or an ``epochs`` table that cannot be used. The
        settings are checked before any epoch is looked at: ``length`` not
        from 1 to 28; ``step_size`` not from 1 to ``length``; a negative
        ``max_gap_days``; a ``descriptive_gate``, ``hourly_wear_rule`` or
        ``cosinor_transform`` that is not one of its values, or a
        ``cosinor_transform`` not allowed on ``signal_column``;
        ``signal_column="mad"``; ``hourly_wear_rule="flag_or_signal"`` on a
        column other than ``steps``; a ``max_signal_value`` that is NaN or
        infinite; ``min_valid_days_per_window`` below 5;
        ``min_populated_profile_bins`` not from 1 to 24;
        ``min_valid_hours_per_day`` not a whole number from 1 to 24;
        ``min_wear_fraction_per_hour`` below 0 or above 1. Then,
        from ``epochs``: if it holds more than one participant, epoch length
        or ``source``; if it has no column ``signal_column``; if
        ``deployment_regime`` is not one of its values, or is ``"episodic"``
        with ``respect_sessions=False``; or if a log ``cosinor_transform``
        meets a negative value.
    TypeError
        If ``min_valid_hours_per_day`` or ``min_wear_fraction_per_hour`` is
        not a number: text such as ``"16"``, ``True`` or ``None``.
    KeyError
        If ``epochs`` lacks one of the columns ``participant_id``,
        ``session_id``, ``timestamp``, ``epoch_length_s``, ``source`` and
        ``wear_flag``.
    zoneinfo.ZoneInfoNotFoundError
        If ``timezone`` is a name the IANA time zone database does not know;
        checked before any epoch is looked at. It is a subclass of
        ``KeyError``.

    Warns
    -----
    UserWarning
        When ``length`` is below ``min_valid_days_per_window``: no window can
        have enough valid days, so every window reports
        ``CIRCADIAN_NOT_APPLICABLE``.

    See Also
    --------
    - ``riseup.preprocessing.read_canonical_tables``: read the ``epochs``
      this function takes.
    - ``riseup.preprocessing.read_feature_tables``: read a feature set that a
      command wrote.
    - ``riseup.preprocessing.fit_cosinor_profile`` and
      ``riseup.preprocessing.fit_cosinor_series``: the two cosinor fits.
    - ``riseup.preprocessing.compute_is``,
      ``riseup.preprocessing.compute_iv``,
      ``riseup.preprocessing.compute_l5_m10`` and
      ``riseup.preprocessing.compute_ra``: interdaily stability, intradaily
      variability, L5 and M10, and the relative amplitude.
    - ``riseup.preprocessing.sensors.accelerometer.aggregate_sleep_episodes``:
      makes the nights from ``nightly``.

    Notes
    -----
    A feature set's ``config.json`` records the settings it was made with:
    pass its values to get the rows it holds (``deployment_regime`` changes
    no value, so the example leaves it out). The windowing command passes the
    study's ``DeploymentRegime`` and, unless given ``--timezone``, no time
    zone; the raw-sensor commands' ``--with-features`` pass
    ``descriptive_gate="worn"``, ``hourly_wear_rule="flag"``,
    ``max_signal_value=None`` and the recording's own time zone. Where a
    recording's time zone is not known (its files give only an offset from
    UTC, or its sessions declare different zones), they pass none, and the
    daylight-saving check is not run.

    Examples
    --------
    The example uses the study demo, a dataset of 20 invented people wearing
    a wristband that counts steps and, for all but two of them, records the
    heart rate, and the feature sets the windowing command computed from it.
    Make both first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    python -m riseup.run.windowing --data-root riseup-demo-study --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
    ```

    One participant's hourly epochs:

    >>> from riseup.preprocessing import extract_classical_features, read_canonical_tables
    >>> epochs = read_canonical_tables(
    ...     "riseup-demo-study", tables=["epochs"], epoch_length_s=3600, participant_ids=["demo-005"]
    ... )["epochs"]
    >>> epochs.shape
    (4010, 18)

    Their step counts, with the settings the command was given for them:

    >>> result = extract_classical_features(
    ...     epochs,
    ...     signal_column="steps",
    ...     length=7,
    ...     step_size=1,
    ...     max_gap_days=1,
    ...     descriptive_gate="observed",
    ...     hourly_wear_rule="flag_or_signal",
    ...     max_signal_value=None,
    ...     cosinor_transform="log1p",
    ... )
    >>> sorted(result)
    ['features', 'qc', 'sleep_episodes']
    >>> result["features"].shape, result["qc"].shape
    ((132, 25), (132, 23))

    Each of the participant's six sessions gives 22 windows of seven days.
    The first three, which pass their quality checks:

    >>> result["qc"][["window_start", "n_valid_days", "n_populated_profile_bins", "qc_pass"]].head(3)
      window_start  n_valid_days  n_populated_profile_bins  qc_pass
    0   2025-01-14             7                        24     True
    1   2025-01-15             7                        24     True
    2   2025-01-16             7                        24     True
    >>> result["features"][["window_start", "mean", "cosinor_series_acrophase_h", "IS"]].head(3).round(2)
      window_start    mean  cosinor_series_acrophase_h    IS
    0   2025-01-14  115.64                       14.97  0.26
    1   2025-01-15  114.63                       15.16  0.27
    2   2025-01-16  125.51                       14.80  0.23

    In the first window, the wave fitted to the whole series of hours peaks
    14.97 hours after midnight, just before 3 pm, and an IS of 0.26 says that
    the time of day explains about a quarter of the variation in the hourly
    step counts.

    A window with only six valid days fails, and keeps its descriptive
    measures without circadian ones:

    >>> failed = ~result["qc"]["qc_pass"]
    >>> result["qc"].loc[failed, ["window_start", "n_valid_days", "qc_fail_reasons"]].head(2)
        window_start  n_valid_days          qc_fail_reasons
    102   2025-05-20             6  INSUFFICIENT_VALID_DAYS
    103   2025-05-21             6  INSUFFICIENT_VALID_DAYS
    >>> result["features"].loc[failed, ["window_start", "mean", "IS"]].head(2).round(2)
        window_start    mean  IS
    102   2025-05-20   91.22 NaN
    103   2025-05-21  100.46 NaN

    These are the rows the command stored for this participant:

    >>> from riseup.preprocessing import read_feature_tables
    >>> stored = read_feature_tables("riseup-demo-study", "E3600_L7_S1_steps", participant_ids=["demo-005"])
    >>> result["features"].equals(stored["windowed_features"]), result["qc"].equals(stored["window_qc"])
    (True, True)
    """
    # The classical path: windowing/classical.sweep_windows (circadian and
    # descriptive families), plus sleep_episodes.aggregate_sleep_episodes when
    # `nightly` is given. It works only on an epoch table already in memory, so
    # there is no route to a windowed-feature table that does not go through an
    # epoch table first. The six undefaulted settings are scientific choices that
    # are recorded in a feature store's config.json, and this is the entry point
    # modelling code calls, so a default would make the choice by accident; see
    # sweep_windows for the measurements behind each.
    features_df, qc_df = sweep_windows(
        epochs,
        length=length,
        step_size=step_size,
        signal_column=signal_column,
        max_gap_days=max_gap_days,
        descriptive_gate=descriptive_gate,
        hourly_wear_rule=hourly_wear_rule,
        max_signal_value=max_signal_value,
        respect_sessions=respect_sessions,
        deployment_regime=deployment_regime,
        min_wear_fraction_per_hour=min_wear_fraction_per_hour,
        min_valid_hours_per_day=min_valid_hours_per_day,
        min_valid_days_per_window=min_valid_days_per_window,
        min_populated_profile_bins=min_populated_profile_bins,
        timezone=timezone,
        cosinor_transform=cosinor_transform,
    )

    sleep_episodes = (
        features_sleep.aggregate_sleep_episodes(epochs, nightly) if nightly is not None else None
    )

    return {"features": features_df, "qc": qc_df, "sleep_episodes": sleep_episodes}


#: The keys :func:`_wear_temperature_counts` reports, in order. Every one is
#: ``None`` when the check did not run -- never a zero, which would read as a
#: session with no non-wear at all.
WEAR_TEMPERATURE_KEYS: tuple[str, ...] = (
    "skin_temperature_range_c",
    "n_epochs_temperature_checked",
    "n_epochs_nonwear",
    "n_epochs_nonwear_warm",
    "n_epochs_worn",
    "n_epochs_worn_cold",
)


#: The wear and bound rules every raw-accelerometer sweep uses, stated once. The
#: accelerometer path never emits an undetermined ``wear_flag``, so ``"worn"`` and
#: ``"observed"`` agree on every epoch; ``"flag"`` is the only hourly rule that
#: means anything without a vendor signal channel; and ``enmo`` has no artefact
#: bound of the kind hourly ``steps`` carries. A runner records these on the
#: feature store's ``config.json`` from this mapping rather than restating them.
ACCELEROMETER_SWEEP_RULES = MappingProxyType(
    {"descriptive_gate": "worn", "hourly_wear_rule": "flag", "max_signal_value": None}
)


def extract_subject_features(
    subject: dict,
    *,
    signal_column: str,
    length: int,
    step_size: int,
    max_gap_days: int,
    cosinor_transform: str,
    min_wear_fraction_per_hour: float,
    min_valid_hours_per_day: int,
    min_valid_days_per_window: int,
    min_populated_profile_bins: int,
) -> dict[str, pd.DataFrame]:
    """Sweep one participant's raw-accelerometer epochs into the derived tables.

    :func:`extract_classical_features` over ``subject["epochs"]`` with
    :data:`ACCELEROMETER_SWEEP_RULES` and the recording's own timezone, so those
    rules are decided in one place for every raw-sensor cohort. Computes; writes
    nothing. ``nightly`` is not passed: the interval table is already built.

    Parameters
    ----------
    subject : dict
        :func:`extract_canonical_tables`' output.
    signal_column : str
        As :func:`extract_classical_features`.
    length : int
        As :func:`extract_classical_features`.
    step_size : int
        As :func:`extract_classical_features`.
    max_gap_days : int
        As :func:`extract_classical_features`.
    cosinor_transform : str
        As :func:`extract_classical_features`.
    min_wear_fraction_per_hour : float
        As :func:`extract_classical_features`, required here.
    min_valid_hours_per_day : int
        As :func:`extract_classical_features`, required here.
    min_valid_days_per_window : int
        As :func:`extract_classical_features`, required here.
    min_populated_profile_bins : int
        As :func:`extract_classical_features`, required here.

    Returns
    -------
    dict
        :func:`extract_classical_features`' output: ``features`` and ``qc``.
    """
    return extract_classical_features(
        subject["epochs"],
        signal_column=signal_column,
        length=length,
        step_size=step_size,
        max_gap_days=max_gap_days,
        nightly=None,
        **ACCELEROMETER_SWEEP_RULES,
        min_wear_fraction_per_hour=min_wear_fraction_per_hour,
        min_valid_hours_per_day=min_valid_hours_per_day,
        min_valid_days_per_window=min_valid_days_per_window,
        min_populated_profile_bins=min_populated_profile_bins,
        timezone=subject["provenance"]["timezone"],
        cosinor_transform=cosinor_transform,
    )


def _wear_temperature_counts(
    epochs: pd.DataFrame,
    skin_temperature_range_c: tuple[float, float] | None,
    *,
    temperature: pd.Series | None = None,
) -> dict:
    """Cross-tabulate ``wear_flag`` against a declared skin-temperature band.

    Measurement only, on the epoch table the session produced: nothing here
    changes ``wear_flag``. The point is that a wrist device carrying a skin
    thermopile records the one piece of evidence about wear that does not come
    from the accelerometer, and nothing compared the two.

    Parameters
    ----------
    epochs : pd.DataFrame
        One session's canonical epoch table -- ``wear_flag`` and ``temp_avg``
        are read.
    skin_temperature_range_c : tuple of float or None
        The band in which the channel reads a worn wrist. ``None`` reports
        every key as ``None``: the check did not run, which is a different
        fact from a session with nothing to count.
    temperature : pandas.Series, optional
        Each epoch's temperature, indexed by ``timestamp``, to read instead of
        ``temp_avg``: the session's epoch temperature under the device-case
        range, where ``temp_avg`` took a narrower one (``_process_session``).

    Returns
    -------
    dict
        :data:`WEAR_TEMPERATURE_KEYS`. ``n_epochs_temperature_checked`` is the
        number of epochs with a temperature at all; the four counts below it
        are over those epochs only. ``n_epochs_nonwear_warm`` is the
        accelerometer saying off while the skin reads inside the band, and
        ``n_epochs_worn_cold`` the accelerometer saying on while the skin reads
        **below** it -- above the band is a fault, not a bare wrist, and is
        already covered by ``frac_temperature_out_of_range``.
    """
    if skin_temperature_range_c is None:
        return dict.fromkeys(WEAR_TEMPERATURE_KEYS)

    lower, upper = (float(v) for v in skin_temperature_range_c)
    temp = (
        epochs["temp_avg"].to_numpy(dtype=float)
        if temperature is None
        else temperature.reindex(pd.DatetimeIndex(epochs["timestamp"])).to_numpy(dtype=float)
    )
    measured = ~np.isnan(temp)
    wear = epochs["wear_flag"].astype("boolean")
    # An undetermined epoch is neither worn nor not-worn, so it enters neither
    # count -- unreachable on the accelerometer path, which never emits <NA>,
    # but stated rather than relied on.
    worn = wear.fillna(False).to_numpy(dtype=bool) & measured
    nonwear = (~wear.fillna(True)).to_numpy(dtype=bool) & measured
    with np.errstate(invalid="ignore"):
        warm = (temp >= lower) & (temp <= upper)
        cold = temp < lower
    return {
        "skin_temperature_range_c": [lower, upper],
        "n_epochs_temperature_checked": int(measured.sum()),
        "n_epochs_nonwear": int(nonwear.sum()),
        "n_epochs_nonwear_warm": int((nonwear & warm).sum()),
        "n_epochs_worn": int(worn.sum()),
        "n_epochs_worn_cold": int((worn & cold).sum()),
    }


def _raw_signal_qc(
    time,
    accel: np.ndarray,
    temperature: np.ndarray | None,
    *,
    metadata: dict,
    accel_magnitude_max_g: float | None,
    temperature_range_c: tuple[float, float],
) -> dict:
    """Run ``qc.py``'s plausibility primitives over one subject's raw signal.

    Reports fractions and counts; decides nothing. Each entry is either a
    measurement or ``None`` meaning "not checked", never a silently skipped
    check -- a bound that could not be established has to be visible as
    such, otherwise a clean-looking quality record is indistinguishable from one
    where the check never ran.

    ``ReadErrors`` comes from the reader's own read summary (for an Axivity
    ``.cwa``, ``sensors/accelerometer/cwa_reader.read_cwa``'s block checks),
    surfaced by the dataset adapter (``datasets/axivity/adapt.derive_metadata``);
    it is ``None`` for a source that reports no such count. It counts the
    blocks the reader found corrupt and left out of the signal: the recording
    is still processed, without them.

    ``temperature_conversion`` is how the reader turned the device's raw
    temperature reading into degC (``readers.CWA_TEMPERATURE_CONVERSION`` for
    an Axivity ``.cwa``), as the adapter surfaces it in ``metadata``; ``None``
    where none is reported (a device recording degC, or none). Two stores whose
    ``temp_avg`` came from different conversions are told apart by it.

    Returns
    -------
    dict
        ``n_timestamp_violations``: samples whose timestamp does not
        strictly advance (``0`` on a healthy read; non-zero would mean
        ``adapt_subject``'s stable cross-session sort left duplicate or
        backward ticks in place). ``accel_range_g``: the declared per-axis
        range, which sets the magnitude bound. ``accel_rails_g`` /
        ``accel_lsb_g`` / ``frac_accel_axis_saturated``: the device's rails and
        its step at them, as the adapter declares them
        (``rawsignal.accel_rails``), and the fraction of samples with at least
        one axis at either rail (``qc.flag_at_rails``).
        ``accel_magnitude_max_g`` / ``frac_accel_out_of_range``: the
        magnitude bound and the fraction beyond it. ``temperature_range_c``
        / ``frac_temperature_out_of_range``: likewise. ``read_errors``: the
        adapter's ``ReadErrors``. ``temperature_conversion``: the adapter's
        ``temperature_conversion``.

    Notes
    -----
    Two distinct accelerometer checks, because ``|a| > accelRange`` is
    **not** an error and reporting it as one is misleading: a device with a
    +/-8 g per-axis range produces magnitudes up to ``sqrt(3) * 8 = 13.86``
    g whenever more than one axis is large, which is ordinary vigorous
    wrist movement, so a check against that bound flags legitimate samples.
    The two quantities actually worth reporting are:

    - ``frac_accel_axis_saturated`` -- samples with any axis at either of
      the device's rails, within half a count. This is clipping, and it is
      what GGIR's own clipping detector looks at (it flags a 15-minute window
      where >30% of values approach the sensor maximum). A clipped sample sits
      exactly at a rail, and the rails are the device's own, which are rarely
      symmetric: an E4 reads -128 to +127 counts at 64 per g, so its rails are
      -2.000 and +1.984 g, and a test at +/-2 g would never see the positive
      one. So the adapter declares them and nothing here assumes them.
    - ``frac_accel_out_of_range`` -- magnitude beyond
      ``sqrt(3) * accelRange``, which no correctly-scaled recording from
      that device can produce at all. Non-zero here means a unit or scaling
      error, not vigorous movement.
    """
    n_timestamp_violations = int(np.count_nonzero(qc.check_timestamps_monotonic(time)))

    axis_range = metadata.get("accel_range_g")
    bound = accel_magnitude_max_g
    if bound is None and axis_range is not None:
        bound = float(np.sqrt(3.0) * axis_range)

    if bound is None:
        frac_accel = None
    else:
        magnitude = qc.accel_magnitude(accel)
        frac_accel = float(np.mean(qc.flag_out_of_range(magnitude, 0.0, float(bound))))

    # The device's rails as its adapter declares them; None (sessions that
    # disagree, a file that does not say) reports the check as not run, never
    # one run against a guessed symmetric range.
    rails = metadata.get(rawsignal.ACCEL_RAILS_KEY)
    lsb = metadata.get(rawsignal.ACCEL_LSB_KEY)
    if rails is None or lsb is None:
        rails = lsb = None
        frac_saturated = None
    else:
        rails = [float(rails[0]), float(rails[1])]
        lsb = float(lsb)
        saturated = qc.flag_at_rails(accel, rails, lsb).any(axis=-1)
        frac_saturated = float(np.mean(saturated))

    # Mirrors the accel-bound convention above: a bound that could not be
    # applied is reported as None ("not checked"), never as a clean 0.0 that
    # is indistinguishable from a check that ran and found nothing.
    if temperature is None:
        bounds_c = None
        frac_temperature = None
    else:
        lower, upper = temperature_range_c
        bounds_c = [float(lower), float(upper)]
        frac_temperature = float(
            np.mean(qc.flag_out_of_range(temperature, float(lower), float(upper)))
        )

    return {
        "n_timestamp_violations": n_timestamp_violations,
        "accel_range_g": None if axis_range is None else float(axis_range),
        rawsignal.ACCEL_RAILS_KEY: rails,
        rawsignal.ACCEL_LSB_KEY: lsb,
        "frac_accel_axis_saturated": frac_saturated,
        "accel_magnitude_max_g": None if bound is None else float(bound),
        "frac_accel_out_of_range": frac_accel,
        "temperature_range_c": bounds_c,
        "frac_temperature_out_of_range": frac_temperature,
        "has_temperature": temperature is not None,
        "read_errors": metadata.get("read_errors"),
        "temperature_conversion": metadata.get("temperature_conversion"),
    }
