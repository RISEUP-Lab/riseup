"""Empatica E4: fetched session dicts -> the raw signal table. **Pure.**

No I/O of any kind -- no file read, no network, no credentials. That is the
whole point of the fetch/adapt split: the entire
scientific content of this adapter is unit-testable on a laptop with
no dataset root reachable, while everything needing a filesystem stays in
``fetch.py``. An AST guard in ``tests/preprocessing/datasets/e4/test_adapt.py``
pins the import list, so the property cannot rot.

Units: the ACC integers are 1/64 g
----------------------------------

``ACC.csv`` holds **signed integers in units of 1/64 g** over a +/-2 g range
(so the raw values run -128..127). Dividing by 64 here, before anything else,
is not cosmetic: ``metrics.enmo`` subtracts exactly 1.0 g, and van Hees
autocalibration's sphere criterion is meaningless off-scale. After the
conversion, ``|a|`` has a mean of about 1 g -- gravity.

The declared range also gives ``_raw_signal_qc`` a computed magnitude bound
(``sqrt(3) * accel_range_g``) instead of "not run".

**The rails are not +/-2 g.** An 8-bit two's-complement reading runs from -128
to +127 counts, so the E4 saturates at -2.000 g and at +1.984 g, one count short
of +2 g on the positive side. The adapter declares exactly those
(:data:`ACC_COUNT_MIN`, :data:`ACC_COUNT_MAX`, ``rawsignal.accel_rails``), and
the saturation fraction counts a sample at either.

**Quantisation is worse than an AX3/AX6 and this matters.** +/-2 g at 1/64 g is
**15.6 mg per LSB**, while sleep-time ENMO is O(10 mg) -- i.e. sub-LSB. ENMO
stays computable, but comparing E4 ENMO to Axivity ENMO naively is a mistake.

The time axis is reconstructed, and says so
-------------------------------------------

The dataset-root contract forbids ``StartTime + arange(n)/fs``, because a
device's sampling interval can *wander*, and that reconstruction then drifts
from the times the device recorded.

**E4 is the sanctioned exception**: its CSVs contain no time column at all, so
the reconstruction is not a discarding of a recorded axis -- it is the only
record of time that exists. The rule's failure mode requires an axis to throw
away. So ``metadata["time_axis"]`` is ``"reconstructed"`` here (the Axivity pathway declares
``"recorded"``), and the distinction lives on the metadata rather than in a
comment.

Two things follow, and both are implemented rather than hoped for:

- **The arithmetic is integer-nanosecond, and DST-correct.** The axis is built
  in UTC and only then converted to the session's zone and stripped of it.
  Every E4 rate divides 10^9 exactly (32 Hz -> 31,250,000 ns; 64 Hz ->
  15,625,000; 4 Hz -> 250,000,000), asserted in :func:`build_time_axis` rather
  than assumed. Doing it in naive local time silently corrupts every session
  crossing a DST transition, and a cohort recorded over several years crosses many.
  Adding float seconds is wrong for a different reason: 1.6e9 plus a 1/64 s
  step needs 16 significant digits, at the edge of float64.
- **The device's real clock drift is reported, not hidden.** Each stream ends
  at its own time -- tens of seconds apart within one session -- which
  is the visible fingerprint of that drift. It is recorded per session as
  ``StreamEndOffsetsS``, and ``AchievedSamplingFrequency`` is deliberately
  ``None``: a reconstructed axis is exact by construction, so "measuring" its
  achieved rate would report the nominal one back and imply a perfect clock.

Temperature reaches the accelerometer grid by a named hold
-----------------------------------------------------------

E4 TEMP is 4 Hz, ACC is 32 Hz, and ``rawsignal``'s table carries one
``temperature`` column on one axis. :func:`align_to_grid` puts TEMP on the ACC
axis by **nearest-sample hold with edge clamping** -- never interpolation, so
no intermediate temperature value is manufactured. Skin temperature is slowly
varying and a hold is the honest reconstruction. What it did is recorded per
session as ``TemperatureResampling``, so a reader can see the operation rather
than infer it.

All E4 streams share ``t0`` exactly (only ``HR.csv`` differs, at ``t0 + 10 s``,
and HR is not read on this path), so clamping only ever affects a tail of the
length of the end-divergence above.
"""

import warnings

import numpy as np
import pandas as pd

from ...provenance import ParticipantRefused
from ...provenance import agreed_value as _single_or_none
from ...provenance import compose_source as _compose_source
from ...provenance import value_by_session as _value_by_session
from ...rawsignal import ACCEL_COLUMNS as _ACCEL_COLUMNS
from ...rawsignal import BVP_COLUMN as _BVP_COLUMN
from ...rawsignal import EDA_COLUMN as _EDA_COLUMN
from ...rawsignal import MODALITY_ACCELEROMETER as _MODALITY_ACCELEROMETER
from ...rawsignal import MODALITY_BVP as _MODALITY_BVP
from ...rawsignal import MODALITY_EDA as _MODALITY_EDA
from ...rawsignal import NO_FILE as _NO_FILE
from ...rawsignal import NO_SAMPLE_REASONS_KEY as _NO_SAMPLE_REASONS_KEY
from ...rawsignal import NO_SAMPLES as _NO_SAMPLES
from ...rawsignal import SESSION_COLUMN as _SESSION_COLUMN
from ...rawsignal import TEMPERATURE_COLUMN as _TEMPERATURE_COLUMN
from ...rawsignal import TIME_COLUMN as _TIME_COLUMN
from ...rawsignal import accel_rails as _accel_rails
from ...rawsignal import time_ordered as _time_ordered
from ...timebase import NS_PER_S
from ...timebase import align_to_grid as _align_to_grid

#: Re-exported from ``rawsignal.py`` so the raw signal table's column names
#: have exactly one definition at both ends of the adapter/pipeline contract.
TIME_COLUMN: str = _TIME_COLUMN
SESSION_COLUMN: str = _SESSION_COLUMN
ACCEL_COLUMNS: tuple[str, ...] = _ACCEL_COLUMNS
TEMPERATURE_COLUMN: str = _TEMPERATURE_COLUMN
EDA_COLUMN: str = _EDA_COLUMN
BVP_COLUMN: str = _BVP_COLUMN
MODALITY_ACCELEROMETER: str = _MODALITY_ACCELEROMETER
MODALITY_EDA: str = _MODALITY_EDA
MODALITY_BVP: str = _MODALITY_BVP

#: ``ACC.csv`` counts per g. See the module docstring -- this is the single
#: most consequential line in the file.
ACC_LSB_PER_G: float = 64.0

#: The E4's fixed per-axis dynamic range, in g. Not configurable on the device
#: and not recorded in any file it writes, so the adapter supplies it.
ACCEL_RANGE_G: float = 2.0

#: The lowest and highest count ``ACC.csv`` holds: the device's reading is an
#: 8-bit two's-complement integer. At :data:`ACC_LSB_PER_G` these are the rails,
#: -2.000 and +1.984 g, where a saturated sample sits.
ACC_COUNT_MIN: int = -128
ACC_COUNT_MAX: int = 127

#: ``ManufacturersModelName``. Constant, because ``info.txt`` describes the
#: files' format and names no device.
DEVICE_MODEL: str = "E4"

#: Each raw stream's sampling rate, in Hz: fixed on the E4, the same on every
#: device, and what row 1 of the stream's file states. Device knowledge,
#: declared once, as ``datasets/eplus/adapt.ADMISSIBLE_RATES_HZ`` declares the
#: EmbracePlus's: ``synthetic`` writes each file at its rate, and the ``e4``
#: command reads the skin conductance rate before any file is opened, so that a
#: setting no session at that rate can use is refused as the command is parsed
#: (``riseup.run._entry.refuse_unbuildable``). A session is still processed at
#: the rate its own file states, and checked against that rate once it is read.
RATES_HZ: dict[str, float] = {"ACC": 32.0, "BVP": 64.0, "EDA": 4.0, "TEMP": 4.0}

#: The stream each sensor other than the accelerometer is read from, and the
#: signal and columns a session without it lacks, in the words of the warning.
OTHER_STREAMS: dict[str, tuple[str, str, str]] = {
    MODALITY_EDA: ("EDA", "skin conductance", "eda_* columns are"),
    MODALITY_BVP: ("BVP", "its pulse wave", "hr_avg, bvp_quality_mean and prv_* are"),
}

#: The one honest value: E4 CSVs carry no time column. See the module docstring.
TIME_AXIS: str = "reconstructed"

#: What the E4's temperature channel measures (``calibration.TEMPERATURE_KINDS``): an infrared thermopile on the
#: skin, not the accelerometer's own. Device knowledge, declared once: the metadata carries it to the calibration
#: and to ``temp_avg``'s plausible range, and a build records the range it resolves to (``run._entry.device_settings``).
TEMPERATURE_KIND: str = "skin"


def build_time_axis(t0_unix: float, n_samples: int, fs: float, timezone: str) -> np.ndarray:
    """Reconstruct one stream's time axis as naive local ``datetime64[ns]``.

    UTC first, then convert, then drop the zone -- never arithmetic in naive
    local time, which silently corrupts any session crossing a DST transition.

    Parameters
    ----------
    t0_unix : float
        The stream's own first-row value: session start in UNIX seconds, UTC.
        Split into whole seconds and a nanosecond remainder before scaling,
        because ``t0 * 1e9`` is ~1.6e18 and exceeds float64's 2^53 exact-integer
        range.
    n_samples : int
        Number of samples in the stream.
    fs : float
        The stream's own second-row value, in Hz.
    timezone : str
        IANA zone the recording was made in, e.g. ``"Europe/London"``.
        Validated in ``fetch.read_session_index``, so a bad name has already
        raised by the time it reaches here.

    Returns
    -------
    numpy.ndarray
        ``datetime64[ns]``, length ``n_samples``, naive local time -- the
        package's convention (``rawsignal.TIME_COLUMN``).

    Raises
    ------
    ValueError
        If ``fs`` does not divide one second into a whole number of
        nanoseconds -- an inexact step would accumulate error over the millions
        of samples of a two-day session -- or if ``timezone`` is ``None``. A
        reconstructed axis with no zone cannot be expressed in local time, and
        defaulting to UTC would silently shift every epoch by an hour or two.
    """
    if timezone is None:
        raise ValueError(
            "E4's time axis is reconstructed from a UTC start and a rate, so it "
            "cannot be expressed in naive local time without the recording's IANA "
            "zone. The study's participants file supplies it (column 'timezone'); a "
            "session missing it is unadaptable, not defaultable to UTC."
        )
    if NS_PER_S % int(fs) or float(int(fs)) != float(fs):
        raise ValueError(
            f"sampling rate {fs} Hz does not divide 1 s into whole nanoseconds, so "
            "the reconstructed axis would drift. Every E4 rate does (32 Hz -> "
            "31,250,000 ns; 64 Hz -> 15,625,000; 4 Hz -> 250,000,000), so this "
            "means the file's second row is not a rate this adapter understands."
        )

    step_ns = NS_PER_S // int(fs)
    whole_s = int(t0_unix)
    # The fractional part is < 1, so this multiplication is exact.
    frac_ns = round((t0_unix - whole_s) * NS_PER_S)
    t0_ns = whole_s * NS_PER_S + frac_ns

    offsets = np.arange(n_samples, dtype="int64") * step_ns
    utc = pd.to_datetime(offsets + t0_ns, unit="ns", utc=True)
    local = utc.tz_convert(timezone).tz_localize(None).to_numpy(dtype="datetime64[ns]")

    # A DST *spring-forward* leaves the local axis monotonic with a one-hour
    # gap, which is exactly what the wall clock did and is fine -- a session
    # spanning a spring-forward steps 01:59:59.97 -> 03:00:00.
    #
    # A DST *fall-back* is not fine: it repeats an hour, so the naive-local
    # axis goes backwards and an hour of timestamps is duplicated. Downstream
    # that surfaces as `assert_canonical_epochs` rejecting duplicate
    # (participant_id, timestamp) keys, several stages away from the cause and
    # with a message about uniqueness rather than about a clock. Catch it here,
    # where the session and the instant can both be named.
    #
    # A fall-back inside a two-day session is rare, which is precisely why it
    # is written down rather than left to be rediscovered. Resolving it needs a
    # policy for representing a repeated local hour, which is an open question
    # and not this adapter's to settle.
    if n_samples > 1:
        backwards = np.flatnonzero(np.diff(local.astype("int64")) < 0)
        if backwards.size:
            at = pd.Timestamp(local[backwards[0]])
            raise ParticipantRefused(
                f"the reconstructed local time axis goes backwards at {at} in "
                f"{timezone}. That is a daylight-saving fall-back: the local hour "
                "repeats, so an hour of samples would carry duplicate timestamps and "
                "the canonical epoch gate would reject them as non-unique keys. How "
                "a repeated local hour should be represented is an open scientific "
                "question and is not this adapter's to decide."
            )
    return local


#: The nearest-sample hold that puts TEMP onto the ACC axis (and onto the EDA
#: axis for Kleckner's rule 3). Defined once in ``timebase.py`` since the
#: EmbracePlus adapter came to need the identical operation; re-exported here
#: so this module's public surface and every caller are unchanged.
align_to_grid = _align_to_grid


def derive_metadata(session: dict) -> dict:
    """Build one session's sidecar from its streams and the study's row.

    The E4 analogue of ``datasets/axivity/adapt.derive_metadata``, and it carries
    the same key names wherever the fact is the same one, so the QC JSON has one
    shape across cohorts. Where E4 genuinely differs, the value says so rather
    than being padded to look like the Axivity pathway's.

    Parameters
    ----------
    session : dict
        One entry as ``fetch.fetch_session`` returns it.

    Returns
    -------
    dict
        ``StartTime``, ``SamplingFrequency`` (the ACC rate -- the pipeline's
        grid), ``AchievedSamplingFrequency`` (``None``; see the module
        docstring), ``TimeAxis``, ``DeviceID`` (the study's ``device_sn``, since
        no E4 file records one), ``ReadErrors`` (``None``: parsing a CSV has no
        error count, and ``None`` means unknown, never zero),
        ``ManufacturersModelName``, ``RecordingTimezone``, ``accelRange``, plus
        the E4-specific ``SessionCode``, ``ParticipantId``, ``DurationHours``,
        ``StreamEndOffsetsS``, ``TemperatureResampling``, ``EmptyStreams``
        (streams read that hold no sample) and ``MissingStreams`` (streams
        asked for whose file the session lacks: ``TEMP``, ``EDA`` or ``BVP``).

    Raises
    ------
    ValueError
        If the session carries no ``ACC`` stream, or that stream is empty.
    """
    streams = session["streams"]
    meta = session.get("meta") or {}
    if "ACC" not in streams:
        raise ValueError(
            f"session {session.get('session_id')!r} has no ACC stream; the "
            "accelerometer pipeline is what this adapter feeds"
        )
    acc = streams["ACC"]
    if acc["n_samples"] == 0:
        raise ValueError(
            f"{_session_label(session)}: ACC.csv holds no samples, so the session has no "
            "recording to process. An empty recording is reported, never emitted as zero "
            "rows that would read downstream as a participant who wore nothing."
        )

    timezone = meta.get("timezone")
    time = build_time_axis(acc["t0_unix"], acc["n_samples"], acc["fs"], timezone)

    # The drift fingerprint: where each stream ENDS relative to ACC, in seconds.
    # This, not a recomputed "achieved" rate, is what a reconstructed axis can
    # honestly say about the device's clock.
    end_offsets = {}
    for name, stream in streams.items():
        if stream is None or stream["n_samples"] == 0:
            end_offsets[name] = None
            continue
        end = stream["t0_unix"] + stream["n_samples"] / stream["fs"]
        acc_end = acc["t0_unix"] + acc["n_samples"] / acc["fs"]
        end_offsets[name] = round(float(end - acc_end), 3)

    return {
        "StartTime": pd.Timestamp(time[0]).isoformat(),
        "SamplingFrequency": float(acc["fs"]),
        # A reconstructed axis is exact at every sample by construction, so a
        # measured "achieved" rate would return the nominal one and imply a
        # clock this device does not have. StreamEndOffsetsS is the honest
        # signal instead.
        "AchievedSamplingFrequency": None,
        "TimeAxis": TIME_AXIS,
        # No E4 file records a device id -- info.txt describes the files'
        # format only -- so this is the study's own serial.
        "DeviceID": meta.get("device_sn"),
        "ReadErrors": None,
        "ManufacturersModelName": DEVICE_MODEL,
        "RecordingTimezone": timezone,
        "accelRange": ACCEL_RANGE_G,
        "SessionCode": session.get("session_id"),
        "ParticipantId": session.get("participant_id"),
        "DurationHours": round(acc["n_samples"] / acc["fs"] / 3600.0, 4),
        "StreamEndOffsetsS": end_offsets,
        "TemperatureResampling": None,
        # Per-modality nominal rates, read from each CSV's own second row rather
        # than assumed from the device spec. `None` where the stream was not
        # read at all, which is different from a stream read and found empty.
        "EdaSamplingFrequency": _stream_rate(streams, "EDA"),
        "BvpSamplingFrequency": _stream_rate(streams, "BVP"),
        "EdaTemperatureResampling": None,
        # Streams that were read and held no samples -- a header-only CSV.
        # Different from a stream not read at all (rate None above) and from
        # one with samples; `adapt_session` fills it.
        "EmptyStreams": sorted(
            name
            for name, stream in streams.items()
            if stream is not None and stream["n_samples"] == 0
        ),
        # Streams asked for whose file the session does not have: only
        # optional ones reach here (fetch.OPTIONAL_STREAMS: TEMP, EDA, BVP),
        # since a missing ACC.csv fails the read.
        "MissingStreams": sorted(name for name, stream in streams.items() if stream is None),
    }


def _stream_rate(streams: dict, name: str) -> float | None:
    """A stream's declared sample rate, or ``None`` if it was not read, its file is missing or states none (0 bytes)."""
    stream = streams.get(name)
    return None if stream is None or stream["fs"] is None else float(stream["fs"])


def _session_label(session: dict) -> str:
    """``participant/session``, as the processing's messages name a session: E4 session names repeat across people."""
    return f"{session.get('participant_id')}/{session.get('session_id')}"


def adapt_session(session: dict) -> dict:
    """Adapt one fetched session into a signal frame plus its sidecar.

    Parameters
    ----------
    session : dict
        One entry as ``fetch.fetch_session`` returns it: ``streams``, ``meta``,
        ``session_id``, ``participant_id``, ``dataset_acronym``.

    Returns
    -------
    dict
        ``{"signal": pd.DataFrame, "extra": dict, "sidecar": dict,
        "session_id": str}``.

        ``signal`` is the **accelerometer** frame -- ``time``, ``session_id``,
        ``x``, ``y``, ``z`` and, when the session's ``TEMP.csv`` holds samples,
        ``temperature`` held onto the ACC axis -- in that order. A session
        whose ``TEMP.csv`` is missing or holds no samples (a header alone, or
        no bytes at all) has no ``temperature`` column, with a warning naming
        the participant, the session and which of the two it was.

        ``extra`` holds one frame per additional modality that this session
        carried, keyed by ``rawsignal.MODALITY_*``: ``"eda"`` (``time``,
        ``session_id``, ``eda``, and ``temperature`` **on the EDA axis** where
        TEMP was read) and ``"bvp"`` (``time``, ``session_id``, ``bvp``). Each
        is on its own axis at its own rate; see ``rawsignal``'s multi-rate
        contract for why they are not merged. A session whose ``EDA.csv`` or
        ``BVP.csv`` is missing or holds no samples has no frame for that
        modality, with a warning naming the participant, the session and
        which of the two it was.

    Raises
    ------
    ValueError
        If ``ACC`` is missing, empty, or not three-column.
    """
    streams = session["streams"]
    sidecar = derive_metadata(session)
    acc = streams["ACC"]

    values = np.asarray(acc["values"], dtype="float64")
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(
            f"session {session.get('session_id')!r}: ACC.csv must hold three columns "
            f"(x, y, z), got shape {values.shape}"
        )
    # THE unit conversion. See the module docstring.
    accel = values / ACC_LSB_PER_G

    time = build_time_axis(
        acc["t0_unix"], acc["n_samples"], acc["fs"], sidecar["RecordingTimezone"]
    )

    signal = pd.DataFrame({name: accel[:, i] for i, name in enumerate(ACCEL_COLUMNS)})
    signal.insert(0, TIME_COLUMN, time)
    signal.insert(
        1,
        SESSION_COLUMN,
        pd.array([session.get("session_id")] * len(signal), dtype="string"),
    )

    temp = streams.get("TEMP")
    # Built once and reused: TEMP is held onto the ACC axis for the
    # accelerometer pipeline AND onto the EDA axis for Kleckner's rule 3, and
    # rebuilding the axis per consumer is how two callers come to disagree
    # about when a stream started.
    temp_time = None
    if temp is not None and temp["n_samples"] > 0:
        temp_time = build_time_axis(
            temp["t0_unix"], temp["n_samples"], temp["fs"], sidecar["RecordingTimezone"]
        )
        aligned, resampling = align_to_grid(
            temp_time, np.asarray(temp["values"], dtype="float64"), time
        )
        signal[TEMPERATURE_COLUMN] = aligned
        sidecar["TemperatureResampling"] = resampling
    elif temp is not None:
        warnings.warn(
            f"{_session_label(session)}: TEMP.csv holds no samples, so the session has no temperature.",
            stacklevel=2,
        )
    elif "TEMP" in streams:
        warnings.warn(
            f"{_session_label(session)}: no TEMP.csv, so the session has no temperature.",
            stacklevel=2,
        )

    # The other raw streams, each on its OWN axis at its OWN rate. Not held onto
    # the ACC grid the way TEMP is: 64 Hz BVP cannot be represented on a 32 Hz
    # grid at all, and a 4 Hz -> 32 Hz hold turns EDA into a staircase whose step
    # edges the phasic high-pass would read as skin conductance responses.
    extra: dict[str, pd.DataFrame] = {}

    eda = streams.get("EDA")
    if eda is not None and eda["n_samples"] > 0:
        eda_time = build_time_axis(
            eda["t0_unix"], eda["n_samples"], eda["fs"], sidecar["RecordingTimezone"]
        )
        eda_frame = _scalar_frame(
            eda_time, np.asarray(eda["values"], dtype="float64"), EDA_COLUMN, session
        )
        # Kleckner 2018's rule 3 judges EDA validity by temperature, so the two
        # must be sample-aligned. Both streams are 4 Hz, so this hold is very
        # nearly the identity -- but "very nearly" is not "exactly": the streams
        # start and stop independently, so the alignment is done rather than
        # assumed, and reported like every other resampling in this adapter.
        if temp_time is not None:
            aligned_eda_temp, eda_temp_resampling = align_to_grid(
                temp_time, np.asarray(temp["values"], dtype="float64"), eda_time
            )
            eda_frame[TEMPERATURE_COLUMN] = aligned_eda_temp
            sidecar["EdaTemperatureResampling"] = eda_temp_resampling
        extra[MODALITY_EDA] = eda_frame
    elif "EDA" in streams:
        # No all-null column, which would read downstream as a signal present.
        _warn_without(session, MODALITY_EDA, missing=eda is None)

    bvp = streams.get("BVP")
    if bvp is not None and bvp["n_samples"] > 0:
        bvp_time = build_time_axis(
            bvp["t0_unix"], bvp["n_samples"], bvp["fs"], sidecar["RecordingTimezone"]
        )
        extra[MODALITY_BVP] = _scalar_frame(
            bvp_time, np.asarray(bvp["values"], dtype="float64"), BVP_COLUMN, session
        )
    elif "BVP" in streams:
        _warn_without(session, MODALITY_BVP, missing=bvp is None)

    return {
        "signal": signal,
        "extra": extra,
        "sidecar": sidecar,
        "session_id": session.get("session_id"),
    }


def _warn_without(session: dict, modality: str, *, missing: bool) -> None:
    """Warn that the session is processed without ``modality``'s signal: its file is missing, or holds no samples."""
    stream, words, columns = OTHER_STREAMS[modality]
    why = f"no {stream}.csv" if missing else f"{stream}.csv holds no samples"
    warnings.warn(
        f"{_session_label(session)}: {why}, so the session is processed without {words}: its {columns} empty.",
        stacklevel=3,
    )


def no_sample_reasons(sidecars: list[dict]) -> dict[str, dict[str, str]]:
    """Why each session holds no sample of skin conductance or the pulse wave, read from its sidecar. **Pure.**

    The adapter's half of ``rawsignal.NO_SAMPLE_REASONS_KEY``: a stream asked for whose file the session lacks
    (``MissingStreams``) is ``rawsignal.NO_FILE``, one whose file holds no sample (``EmptyStreams``)
    ``rawsignal.NO_SAMPLES``. A stream not read (a sensor left out of the run) is in neither, and says nothing.

    Parameters
    ----------
    sidecars : list of dict
        Each session's sidecar (:func:`derive_metadata`).

    Returns
    -------
    dict
        ``{session_id: {modality: reason}}``, naming only the sessions without a sensor's samples.
    """
    reasons: dict[str, dict[str, str]] = {}
    for sidecar in sidecars:
        said = {}
        for modality, (stream, _, _) in OTHER_STREAMS.items():
            if stream in sidecar.get("MissingStreams", ()):
                said[modality] = _NO_FILE
            elif stream in sidecar.get("EmptyStreams", ()):
                said[modality] = _NO_SAMPLES
        if said:
            reasons[str(sidecar.get("SessionCode"))] = said
    return reasons


def _scalar_frame(time: np.ndarray, values: np.ndarray, column: str, session: dict):
    """One single-channel modality frame, columns in the contract's order."""
    frame = pd.DataFrame({column: values})
    frame.insert(0, TIME_COLUMN, time)
    frame.insert(
        1,
        SESSION_COLUMN,
        pd.array([session.get("session_id")] * len(frame), dtype="string"),
    )
    return frame


#: ``provenance.agreed_value``: the one value every session agrees on, else
#: ``None`` -- "the sessions disagree", never "zero". Defined here, when it and the Axivity adapter's copy (which raised on E4's unhashable
#: per-session dicts) became one definition.

#: Re-exported so this adapter composes ``source`` the same way every other one
#: does. E4 always knows its device -- ``"E4"`` is a constant here, not a
#: reading -- so it never needs the ``model_absent`` state AoU has.
compose_source = _compose_source


def adapt_subject(sessions: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Adapt every session of one participant into a single raw signal table.

    Sessions are concatenated in chronological order so the table reads as one
    time-ordered series -- but each row keeps its :data:`SESSION_COLUMN`,
    because the session is the unit the *pipeline* runs on. Ordering is
    presentational; grouping is scientific. A participant may have several
    sessions, weeks apart and possibly on a different device, and van Hees
    autocalibration fits one offset/scale sphere per deployment.

    Parameters
    ----------
    sessions : list of dict
        As ``fetch.fetch_subject`` returns, in any order -- the result is
        sorted by time regardless.

    Returns
    -------
    tuple
        ``(signal, metadata)``, the contract
        ``sensors_extraction.extract_epochs`` consumes. ``metadata`` carries
        ``sessions`` (each sidecar, in read order), ``dataset_acronym``,
        ``device_model``, ``source``, ``participant_id``,
        ``sampling_frequency_by_session`` (each session's accelerometer rate,
        from its ``ACC.csv``, keyed by ``session_id``), ``time_axis``,
        ``accel_range_g``, ``accel_rails_g`` and ``accel_lsb_g`` (the
        device's rails, :data:`ACC_COUNT_MIN` and :data:`ACC_COUNT_MAX` in g,
        and one count), ``timezone``, ``read_errors``,
        ``stream_sampling_frequency`` and ``no_sample_reasons``
        (:func:`no_sample_reasons`).

    Raises
    ------
    ValueError
        If ``sessions`` is empty.

    Notes
    -----
    **Each session keeps its own zone.** ``build_time_axis`` localises each
    session's axis in the zone its participants row declares, so every row's
    ``time`` is the local clock at that recording, which is what a canonical
    timestamp means. Sessions of one participant may declare different zones;
    each is localised in its own. ``timebase.py``'s assumption is one zone per *recording*, and it holds. The
    participant's ``timezone`` is then ``None`` (``_single_or_none``: the
    sessions disagree), so the window sweep's daylight-saving check, which needs
    one zone, is not run for that participant, and its quality record says
    ``single_timezone_assumed`` false.
    """
    if not sessions:
        raise ValueError("no sessions to adapt")

    adapted = [adapt_session(s) for s in sessions]
    sidecars = [a["sidecar"] for a in adapted]

    # A session's temperature is that session's file alone. Where only some
    # sessions carry it, pd.concat pads the others' rows with NaN, and the
    # pipeline reads a session whose temperature holds no value as a session
    # without temperature (sensors_extraction._session_signal): its temp_avg
    # and its quality record's temperature entries are empty, and the other
    # sessions keep theirs. `adapt_session` has already warned, per session.
    combined = _time_ordered(pd.concat([a["signal"] for a in adapted], ignore_index=True))

    # The extra modalities are concatenated in chronological order, each row
    # keeping its session_id -- and, as for temperature above, a stream one
    # session lacks is KEPT for the sessions that carry it. Here the session
    # simply has no rows: `sensors_extraction._session_slice` hands the
    # pipeline an empty chunk, and that session's channels stay null with its
    # QC saying why. A stream no session carries is left out, and
    # `extract_epochs` gives every session an empty chunk of it, so the
    # participant is built without that signal. Which sessions lacked the
    # stream, and why, is on each sidecar as `MissingStreams` or `EmptyStreams`.
    participant_id = _single_or_none(sessions, "participant_id")
    extra: dict[str, pd.DataFrame] = {}
    for modality in (MODALITY_EDA, MODALITY_BVP):
        carrying_modality = [modality in a["extra"] for a in adapted]
        if not any(carrying_modality):
            continue
        if not all(carrying_modality):
            lacking = [a["session_id"] for a, c in zip(adapted, carrying_modality) if not c]
            warnings.warn(
                f"{participant_id}: {len(lacking)} of {len(carrying_modality)} session(s) carry no "
                f"{modality!r} samples ({lacking}); their {modality!r} channels stay "
                "null and the stream is kept for the rest.",
                stacklevel=2,
            )
        frame = pd.concat(
            [a["extra"][modality] for a in adapted if modality in a["extra"]],
            ignore_index=True,
        )
        extra[modality] = _time_ordered(frame)

    accel_range = _single_or_none(sidecars, "accelRange")
    zone = _single_or_none(sidecars, "RecordingTimezone")
    device_model = _single_or_none(sidecars, "ManufacturersModelName")
    acronym = _single_or_none(sessions, "dataset_acronym")

    metadata = {
        "sessions": sidecars,
        "dataset_acronym": None if acronym is None else str(acronym),
        "device_model": None if device_model is None else str(device_model),
        # Composed in the pure half, so `source` is a fact about the dataset
        # rather than a string the caller had to remember to pass -- and so a
        # caller overriding it is visibly overriding something already known.
        "source": compose_source(acronym, device_model),
        "participant_id": None if participant_id is None else str(participant_id),
        # Per session, so the pipeline re-grids each deployment at the rate its
        # own ACC.csv declares. The E4's accelerometer rate is fixed, so on this
        # device every entry is the same; the map is the shared adapter
        # contract, not an E4 necessity.
        "sampling_frequency_by_session": _value_by_session(
            [a["session_id"] for a in adapted], sidecars, "SamplingFrequency"
        ),
        "time_axis": _single_or_none(sidecars, "TimeAxis"),
        # Device knowledge: the E4's temperature is an infrared thermopile on
        # the skin, not the accelerometer's own, so calibration drops its
        # temperature term (calibration.TEMPERATURE_KINDS).
        "temperature_kind": TEMPERATURE_KIND,
        "accel_range_g": None if accel_range is None else float(accel_range),
        # Device knowledge: the 8-bit reading's extreme counts, the same on
        # every E4, so no session can disagree.
        **_accel_rails(ACC_COUNT_MIN, ACC_COUNT_MAX, 1.0 / ACC_LSB_PER_G),
        "timezone": None if zone is None else str(zone),
        # Parsing a CSV has no error count. None means unknown, never zero --
        # reporting 0 would claim a clean read this path cannot verify.
        "read_errors": None,
        # Each modality's own nominal rate, where every session agrees -- a
        # descriptive summary. What `resample_hz="nominal"` grids onto is
        # `sampling_frequency_by_session` above, never this.
        "stream_sampling_frequency": _stream_rates(sidecars),
        # Why a session holds no sample of a sensor asked for: its file missing, or holding none. The pipeline
        # writes it into the session's quality record (rawsignal.NO_SAMPLE_REASONS_KEY).
        _NO_SAMPLE_REASONS_KEY: no_sample_reasons(sidecars),
    }
    if not extra:
        # One clock, so hand back the single frame -- the shape every
        # single-sensor adapter uses, and the one `_as_modality_frames`
        # normalises. A dict of one would be uniform and less honest.
        return combined, metadata
    return {MODALITY_ACCELEROMETER: combined, **extra}, metadata


def _stream_rates(sidecars: list[dict]) -> dict:
    """Nominal Hz per modality, where every session agrees; ``None`` otherwise."""
    accel_rate = _single_or_none(sidecars, "SamplingFrequency")
    rates = {MODALITY_ACCELEROMETER: None if accel_rate is None else float(accel_rate)}
    for modality, key in ((MODALITY_EDA, "EdaSamplingFrequency"), (MODALITY_BVP, "BvpSamplingFrequency")):
        value = _single_or_none(sidecars, key)
        if value is not None:
            rates[modality] = float(value)
    return rates
