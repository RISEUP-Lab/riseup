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

import warnings
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from riseup.preprocessing import qc, rawsignal, schema, timebase
from riseup.preprocessing.sensors.accelerometer import (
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

#: Plausible range, in degrees Celsius, for a wrist-worn device's own
#: temperature channel -- wide enough to span skin contact and a device left
#: in a cold or warm room, narrow enough that a sensor fault or a
#: mis-scaled channel falls outside.
#: Not a cited external standard; neither skdh nor GGIR documents one, and
#: getting this wrong in the other direction is exactly what produced the
#: DETACH/GENEActiv temperature-threshold problem this pipeline already hit.
DEFAULT_TEMPERATURE_RANGE_C = (10.0, 45.0)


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
    temperature_range_c: tuple[float, float] = DEFAULT_TEMPERATURE_RANGE_C,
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
        modalities are left-joined onto the epochs it emits. A modality
        requested but absent from **every** session of the adapter's output
        raises -- asking for a stream the cohort never recorded is a caller
        error, and an empty channel would read as measured-and-null. A modality one session lacks while others
        carry it is **not** that case: that session's channels stay null and
        its QC says the stream held no samples.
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
        Default 60.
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
        ``apply``).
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
        temperature channel. Default :data:`DEFAULT_TEMPERATURE_RANGE_C`.
        Ignored for a device that records no temperature, where the check is
        reported as not run rather than silently passed.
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
    NotImplementedError
        If ``sensor`` names a modality whose pipeline is not built.
    ValueError
        If no ``source`` is given and the adapter reports none; if ``dataset``
        is unknown; if ``wear_method="detach"`` is requested
        for a subject whose raw-signal table has no ``temperature`` channel;
        or if ``resample_hz="nominal"`` but the adapter declares no nominal
        rate for a session (``sampling_frequency_by_session``).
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
      algorithm. The default ``"accel_threshold"`` (skdh's SD and range rule)
      reads movement alone and is device-agnostic.
    - **The temperature plausibility check does not run**, and reports
      ``None`` rather than a clean ``0.0``.

    Nothing else is affected: ENMO, MAD, epoching, HDCZA, Cole-Kripke,
    staging and every canonical column are computed identically. ``skdh``'s
    own internal temperature-based wear gate inside ``Sleep`` is already
    disabled by default here for an unrelated reason (see
    ``sensors/accelerometer/sleep_window.py``), so it costs nothing further.
    """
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
            "(the remaining sensors/ modalities are declared placeholders; vendor data has no "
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
    sensors = tuple(s for s in _SUPPORTED_SENSORS if s in sensors)

    # Step 1: fetch() -> adapt() -- get this subject's raw signal table
    # (time/session_id/x/y/z/temperature, still in the device's native units)
    # into memory via the dataset adapter.
    raw, metadata = _read_subject(
        data_root, subject_id, dataset=dataset, fetch_kwargs=fetch_kwargs
    )
    # A shallow copy: the accelerometer frame is taken out of it below, so that
    # nothing but this function holds it, and the adapter's own dict is left as it was.
    frames = dict(_as_modality_frames(raw, dataset=dataset))
    raw = frames[rawsignal.MODALITY_ACCELEROMETER]

    missing = [s for s in sensors if s not in frames]
    if missing:
        raise ValueError(
            f"{subject_id}: sensors={sensors!r} asks for {missing}, which the {dataset!r} "
            f"adapter did not produce (it returned {sorted(frames)}). Emitting an empty "
            "channel instead would make an absent stream read as a measured-and-null one."
        )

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

    # Fail at the boundary, where the subject can be named, rather than several
    # stages in with a bare "temperature is required for method='detach'".
    if rawsignal.TEMPERATURE_COLUMN not in raw.columns and wear_method == "detach":
        raise ValueError(
            f"{subject_id}: wear_method='detach' needs a temperature channel, and this "
            "subject's raw-signal table has none (ActiGraph .gt3x records no "
            "temperature -- see sensors/accelerometer/readers.channels_for). Use "
            "wear_method='accel_threshold', the device-agnostic van Hees SD+range "
            "default."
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

    per_session: list[dict] = []
    for code, session_label in enumerate(labels):
        # Taken out of `pending`, so that the arrays handed to the chain hold the
        # session's rows and nothing else does.
        signal = _session_signal(pending[code])
        pending[code] = None
        extra_chunks = {
            name: _session_slice(frames[name], session_label) for name in extra_sensors
        }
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
            "qc": _aggregate_qc(per_session),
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
                    "resampling": s["resampling"],
                    "qc": s["qc"],
                    # The coefficients of the calibration fit applied, or
                    # None, so a degenerate accepted fit can be seen; and of a
                    # fit skdh rejected, or None, never applied.
                    "calibration_applied_fit": s["calibration_applied_fit"],
                    "calibration_rejected_fit": s["calibration_rejected_fit"],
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
    "calibration_rejected": "any",
    "calibration_temperature_term": "const",
    "n_nightly_rows": "sum",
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
    """Roll per-session QC reports up to one subject-level report."""
    weights = np.array([s["n_samples"] for s in per_session], dtype="float64")
    return _aggregate_sessions([s["qc"] for s in per_session], weights)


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
    (``(N,)``, or ``None`` for a device that records none: Axivity ``.cwa`` and
    GENEActiv ``.bin`` record it, ActiGraph ``.gt3x`` does not, and
    ``readers.channels_for()`` declares which), each in the dtype the adapter
    gave it. A dict, because :func:`_process_session` takes the arrays out of it:
    once nothing else holds them, the session's raw rows are freed as soon as the
    chain has re-gridded them.
    """
    return {
        "time": chunk[rawsignal.TIME_COLUMN].to_numpy(),
        "accel": chunk[list(rawsignal.ACCEL_COLUMNS)].to_numpy(),
        "temperature": (
            chunk[rawsignal.TEMPERATURE_COLUMN].to_numpy()
            if rawsignal.TEMPERATURE_COLUMN in chunk.columns
            else None
        ),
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
        ``calibration_applied_fit``, ``calibration_rejected_fit``, ``fs``,
        ``n_samples`` and ``session_id``.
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
    qc_report = _raw_signal_qc(
        time,
        accel,
        temperature,
        metadata=metadata,
        accel_magnitude_max_g=settings.accel_magnitude_max_g,
        temperature_range_c=settings.temperature_range_c,
    )

    # Step 3: resample onto a true uniform clock grid (resampling.py), unless
    # disabled. The device's real sampling interval wanders, and every skdh
    # stage below indexes by sample position assuming a uniform axis.
    resample_provenance = None
    if settings.resample_hz is not None:
        # "nominal" is THIS session's configured rate, never a subject-wide
        # one: a person's deployments may be configured differently, and each
        # is re-gridded at the rate its own file declares.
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
    # The calibrated signal, or the same one where no fit was applied; the
    # uncalibrated signal is not read again, so this lets it go.
    accel = calib.pop("accel")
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
    # Every stage from here reads the gap-filled arrays, so the ones before the
    # fill go (where there was no gap to fill, they are the same arrays).
    del time, accel, temperature

    # Step 6: bin the calibrated, gap-filled signal into fixed-length epochs
    # (epoching.py), computing ENMO/MAD inline while grouping.
    epochs = epoching.epoch_raw_signal(
        processed["time"],
        processed["accel"],
        processed["wear_flag"],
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
            f"{label}: HDCZA found no day window of at least skdh's min_day_hours, "
            "so this session has no detected night and every epoch's sleep_stage "
            "is <NA>; its other channels are kept.",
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
            # with a header-only EDA.csv, say) while others of the same
            # participant did. The channels stay null for this session --
            # which already means "this modality did not cover this epoch"
            # -- and the QC says so. One empty file costs neither the other
            # sessions' stream nor any deployment's accelerometer output.
            modality_qc[name] = {
                "skipped": "no samples in this session",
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
        # Outside `qc`: a per-session dict, None where no fit was applied or
        # rejected, has no honest subject-level reduction (`_reduce` would
        # turn one rejected session among several into None, reading as none
        # rejected).
        "calibration_applied_fit": calib["applied_fit"],
        "calibration_rejected_fit": calib["rejected_fit"],
        "epochs": epochs,
        "nightly": nightly,
        "minute_sleep": minute_sleep,
        "resampling": resample_provenance,
        "qc": {
            **qc_report,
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
            # A fit was APPLIED. A fit skdh attempted and rejected is
            # calibrated False with calibration_rejected True, its coefficients
            # kept per session outside `qc`.
            "calibrated": bool(calib["calibrated"]),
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
            **_wear_temperature_counts(epochs, settings.skin_temperature_range_c),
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
    import importlib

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


def extract_canonical_tables(
    data_root,
    subject_id: str,
    *,
    participant_id: str,
    dataset: str,
    signal_column: str,
    min_wear_fraction_per_hour: float,
    min_valid_hours_per_day: int,
    aggregate_to: int | None,
    **epoch_kwargs,
) -> dict:
    """One participant, native files -> their share of every produced canonical table.

    :func:`extract_epochs`, then the two tables built from its output and the
    optional coarser epoch table: the assembly every raw-sensor runner performs,
    in one place.

    Parameters
    ----------
    data_root : Path
        Dataset root -- never hardcoded.
    subject_id : str
        As :func:`extract_epochs`.
    participant_id : str
        As :func:`extract_epochs`.
    dataset : str
        As :func:`extract_epochs`.
    signal_column : str
        The epoch column ``daily`` names as its signal
        (``tables/daily.build_daily_table``): validated for presence, and inert
        under the canonical table's pinned ``wear_rule="flag"``, which reads
        hour and day validity from ``wear_flag``. Required so the caller
        states which column it means.
    min_wear_fraction_per_hour : float
        ``daily``'s hour-validity threshold (``tables/daily.build_daily_table``),
        and the coarser table's ``wear_flag`` threshold, as a fraction of its
        epoch: one rule for "an hour is worn" at both resolutions.
    min_valid_hours_per_day : int
        ``daily``'s day-validity threshold, in hours of wear time.
    aggregate_to : int or None
        Also produce an epoch table at this coarser resolution through
        ``tables/epochs.aggregate_epochs``, which records ``n_valid_minutes`` and
        re-derives ``wear_flag`` from that coverage at
        ``min_wear_fraction_per_hour``. ``enmo``, ``hr_avg`` and
        ``eda_scl_mean`` are averaged over worn source epochs only
        (``tables/epochs.WORN_MEAN_CHANNELS``), so a 3600 s table carries the
        hourly values ``tables/daily.hourly_summary`` gives the extracted
        table. ``None`` produces only the extracted resolution.
    **epoch_kwargs
        Everything else :func:`extract_epochs` takes -- ``epoch_length_s``,
        ``sensors``, ``fetch_kwargs`` and the rest.

    Returns
    -------
    dict
        ``participant_id``; ``epochs``; ``epochs_aggregated`` (or ``None``);
        ``intervals`` (one row per night with a detected sleep window -- a night
        without one has no row); ``daily``; ``provenance``; and ``nightly``,
        ``sleep_window.py``'s own non-canonical frame, carried out so a sweep need
        not re-run sleep detection.

    Raises
    ------
    provenance.ParticipantRefused
        When the adapter declines the participant by design; ``io/batch_run.py``
        records it rather than retrying.
    """
    result = extract_epochs(
        data_root, subject_id, participant_id=participant_id, dataset=dataset, **epoch_kwargs
    )
    epochs, nightly = result["epochs"], result["nightly"]
    intervals = features_sleep.aggregate_sleep_episodes(epochs, nightly)
    daily = daily_table.build_daily_table(
        epochs,
        signal_column=signal_column,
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
    """Canonical epoch table -> windowed classical features (+ sleep episodes).

    Orchestrates the classical path (``windowing/classical.py``'s
    ``sweep_windows`` -> circadian + descriptive features;
    ``sensors/accelerometer/sleep_episodes.py``'s ``aggregate_sleep_episodes``). Operates purely on
    the epoch table already produced by :func:`extract_epochs` -- this is
    what makes "generate epochs, then extract features from them" a real
    dependency rather than just a convention: there is no path to a
    windowed-feature table that does not go through an epoch table first.

    Parameters
    ----------
    epochs : pd.DataFrame
        A single subject's canonical epoch-level table (:func:`extract_epochs`'s
        ``"epochs"`` output, or read back from the store's ``wearables/epochs/``).
    signal_column : str
        Epoch column to sweep for cosinor/NPAR/descriptive features (e.g.
        ``"enmo"`` for the ``datasets/`` path).
    length, step_size : int
        Passed to ``windowing.classical.sweep_windows`` -- no default, always
        explicit.
    max_gap_days : int
        The longest run of missing days a window may bridge. **Required, no
        default**, and cohort-specific -- see ``windowing/classical.py``'s
        *Placing versus bounding*. Undefaulted on purpose: this is the
        documented entry point modelling code calls, and a default
        would make the unbounded reading -- the one that reports a mean over
        days that were never recorded -- what a caller gets by accident.
    descriptive_gate : str
        Which epochs enter ``mean``/``sd``/``cv`` -- a member of
        ``windowing/classical.DESCRIPTIVE_GATES``. **Required, no default.**
    hourly_wear_rule : str
        How an hour's wear is derived on the circadian route -- a member of
        ``tables/daily.HOURLY_WEAR_RULES``. **Required, no default.** Does not
        affect the canonical ``daily`` table, which is pinned to ``"flag"``.
    max_signal_value : float or None
        Ceiling above which a ``signal_column`` value is nulled as a failed
        measurement; ``None`` for no bound. **Required, no default.**

        All three are undefaulted for the reason ``max_gap_days`` is: they are
        scientific choices that bake into the feature store's ``config.json``,
        and this is the entry point modelling code calls. See
        ``windowing/classical.sweep_windows`` for the measurements behind each.
    respect_sessions : bool, optional
        Whether a session boundary breaks a coverage block. Default True.
    deployment_regime : str, optional
        The cohort's declared ``DeploymentRegime``, from
        ``io/canonical.dataset_deployment_regime``. Forwarded to the
        segmentation layer, whose only use for it is to refuse
        ``respect_sessions=False`` on an ``"episodic"`` cohort -- where the hole
        between two deployments is a fact about the study calendar rather than
        about the participant, so no window may span it. ``None`` (default) is a
        root that declares none. It changes no value computed here.
    nightly : pd.DataFrame, optional
        :func:`extract_epochs`'s ``"nightly"`` output for the same subject.
        If provided, ``sleep_episodes`` is also computed
        (``sensors/accelerometer/sleep_episodes.py``'s canonical skdh-endpoint TST/WASO/etc.). If
        omitted, ``"sleep_episodes"`` in the return value is ``None`` --
        e.g. for a caller that only wants windowed features.
    min_wear_fraction_per_hour, min_valid_hours_per_day, min_valid_days_per_window, min_populated_profile_bins
        Passed to ``windowing.classical.sweep_windows`` -- see its docstring for
        defaults and rationale.
    timezone : str or None, optional
        The recording's IANA timezone -- pass :func:`extract_epochs`'s
        ``provenance["timezone"]`` straight through. Enables DST detection
        in the window sweep (``timebase.py``); ``None`` (default) leaves
        that check not run.
    cosinor_transform : {"log_mg_plus_1", "log1p", "raw"}
        Passed to ``windowing.classical.sweep_windows``. **Required, no
        default**, for the reason the
        three value parameters above are: it decides what the cosinor columns
        are a statistic *of*, and the ENMO rule ``"log_mg_plus_1"`` is refused
        on every other column, so a default was one that only ENMO could take.
        Applies to cosinor only. See ``windowing/features/circadian/cosinor.py``.

    Returns
    -------
    dict[str, pd.DataFrame or None]
        ``"features"``, ``"qc"``: ``windowing.classical.sweep_windows``'s
        ``(features_df, qc_df)``. ``"sleep_episodes"``:
        ``sensors.accelerometer.sleep_episodes.aggregate_sleep_episodes`` output, or ``None`` if
        ``nightly`` was not supplied.
    """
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
    epochs: pd.DataFrame, skin_temperature_range_c: tuple[float, float] | None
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

    Returns
    -------
    dict
        :data:`WEAR_TEMPERATURE_KEYS`. ``n_epochs_temperature_checked`` is the
        number of epochs with a ``temp_avg`` at all; the four counts below it
        are over those epochs only. ``n_epochs_nonwear_warm`` is the
        accelerometer saying off while the skin reads inside the band, and
        ``n_epochs_worn_cold`` the accelerometer saying on while the skin reads
        **below** it -- above the band is a fault, not a bare wrist, and is
        already covered by ``frac_temperature_out_of_range``.
    """
    if skin_temperature_range_c is None:
        return dict.fromkeys(WEAR_TEMPERATURE_KEYS)

    lower, upper = (float(v) for v in skin_temperature_range_c)
    temp = epochs["temp_avg"].to_numpy(dtype=float)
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
    such, otherwise a clean-looking QC record is indistinguishable from one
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
    wrist movement. On real wrist recordings that bound flags samples
    routinely -- all of them legitimate. The two quantities actually worth
    reporting are:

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
