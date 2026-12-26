"""Empatica EmbracePlus: fetched deployment dicts -> the raw signal table. **Pure.**

No I/O of any kind -- no file read, no network, no index lookup. The whole
scientific content of this adapter is unit-testable on a laptop with
no dataset root reachable, while everything needing a filesystem stays in
``fetch.py``. An AST guard in ``tests/preprocessing/datasets/eplus/`` pins the
import list so the property cannot rot.

The input is one dict per **deployment** (``fetch.fetch_deployment``): the
deployment's row from the segment index, and one entry per Avro file carrying
that file's UTC offset and, per stream, the block the device wrote -- its own
``timestampStart``, its own corrected ``samplingFrequency`` and its samples.
The output is the multi-rate raw signal table ``rawsignal.py`` allows:
``{"accelerometer": frame, "eda": frame, "bvp": frame}``, each on its own
axis at its own rate, the accelerometer frame carrying ``temperature`` held
onto its axis.

The time axis is piecewise, and reconstructing it is safe here
--------------------------------------------------------------
EmbracePlus ships no per-sample time column. Each stream in each ~30-minute
file gives a start, a rate and an array, so the axis is **piecewise uniform**:
uniform within a block at that block's own corrected rate, re-anchored at
every block. That is what makes ``StartTime + arange(n)/fs`` safe here where
a single start and rate drift by minutes over days on an Axivity: the error is
bounded by the block, and a corrected rate a few parts per million off its
setting accumulates to milliseconds over a full 1800 s block, below one sample
interval. The device's own beat times (``systolicPeaks``), written in the
same file, are what to check the axis against, over every sample of a block
and not only its endpoints. So this adapter declares
``time_axis="reconstructed"``, as the E4 one does.

Each block's axis is ``timestamp_start_us + round(i * 1e6 / rate)`` in
**UTC integer microseconds**, then shifted by **that file's own** UTC offset
into naive local time and scaled to nanoseconds. Neither the study file's
zone nor the vendor's ``metadata/`` is consulted: the offset travels with the
Avro and is the defensible ground truth, and it varies -- across
daylight-saving changes, and when a participant travels.

Consecutive blocks may overlap by one to five samples (the samples
themselves are distinct; only their *reconstructed* timestamps overlap).
Two cases, told apart per sample. An overlap at **distinct** timestamps is
concatenated as it is: the accelerometer's is resolved by the
nearest-neighbour re-gridding ``sensors/accelerometer/resampling`` performs,
the other streams' by their epoching. An overlap at **identical** timestamps
-- two files whose integer-microsecond axes land on the same tick, which
happens whenever the later file starts a whole number of periods before the
earlier one ends -- keeps the **earlier file's** sample and drops the later
one, counted per stream on the sidecar as ``NSamplesCollided``. The re-grid
cannot resolve that case (pandas refuses to reindex a non-unique axis, which
would crash the participant), and a nearest-neighbour pick between two
samples at one instant would have kept one of them anyway; keeping the first
is that pick, made where the axis is built.

Three things a deployment can be refused for, each counted
----------------------------------------------------------
- **A UTC offset that decreases between consecutive files.** A DST fall-back
  (or a westward flight) repeats a stretch of wall clock, so the naive-local
  ``(participant_id, timestamp)`` key collides no matter how well the offset
  knows which hour is which. Splitting at the transition does not remove the
  collision and dropping the repeated span would be silent editing of signal,
  so the deployment is refused and named -- the E4 rule. A spring-forward is
  a gap in the local axis and needs nothing.
- **No accelerometer block survives the length floor.** Every block shorter
  than the caller's ``min_block_s`` is dropped and counted per stream: a
  block of a few seconds, such as one a device writes as it shuts down, can
  carry a rate of 0 Hz or one far from its setting, and a length floor
  removes such blocks and the division by a zero rate with them. The floor rides on the session dict
  because it decides what a row *is*; it has no default.
- **A stream whose rate matches no device setting.** The device's rates are
  configurable per deployment and the vendor writes no nominal value, only
  each block's corrected measured rate. So the nominal rate of every consumed
  stream is *derived*: the median of the surviving blocks' rates, snapped to
  the nearest admissible setting (``ADMISSIBLE_RATES_HZ``) within
  ``RATE_SNAP_TOLERANCE``. A median that snaps to nothing is a device whose
  configuration is not one we know, and re-gridding it onto a guessed rate
  would repeat or drop samples silently, so the deployment is refused. The
  sidecar keeps the measured summary (``StreamRatesHz``) beside the derived
  value (``StreamNominalRatesHz``) so every snap can be checked.

Units
-----
Accelerometer counts scale by each file's own ``imuParams``,
``physicalMax / digitalMax`` (16 g / 32768 = 1/2048 g per count for a file
declaring those), and the declared per-axis range is ``physicalMax``. The
rails are the same file's ``digitalMin`` and ``digitalMax`` at that scale
(:func:`accel_rails_of`): for such a file, -32768 and 32768 counts, -16 and
+16 g. EDA is in microsiemens and may be slightly negative on an unworn device; it is not
clipped here (``sensors/eda/``'s Kleckner rule 1 excludes it). BVP is in the
device's own unit and is deliberately unscaled, but **negated**
(``BVP_SIGN``): the device stores the pulse wave upside down relative to the
E4, and the BVP pipeline's systolic peaks are maxima. Temperature is **skin**
temperature (``TEMPERATURE_KIND``), so it joins the E4 on the ``temp_avg``
split and the skin-band cross-check applies.
"""

import warnings

import numpy as np
import pandas as pd

from ...provenance import ParticipantRefused
from ...provenance import agreed_value as _agreed_value
from ...provenance import compose_source as _compose_source
from ...provenance import value_by_session as _value_by_session
from ...rawsignal import ACCEL_COLUMNS as _ACCEL_COLUMNS
from ...rawsignal import ACCEL_LSB_KEY as _ACCEL_LSB_KEY
from ...rawsignal import ACCEL_RAILS_KEY as _ACCEL_RAILS_KEY
from ...rawsignal import BVP_COLUMN as _BVP_COLUMN
from ...rawsignal import EDA_COLUMN as _EDA_COLUMN
from ...rawsignal import MODALITY_ACCELEROMETER as _MODALITY_ACCELEROMETER
from ...rawsignal import MODALITY_BVP as _MODALITY_BVP
from ...rawsignal import MODALITY_EDA as _MODALITY_EDA
from ...rawsignal import NO_LONG_BLOCK as _NO_LONG_BLOCK
from ...rawsignal import NO_SAMPLE_REASONS_KEY as _NO_SAMPLE_REASONS_KEY
from ...rawsignal import NO_SAMPLES as _NO_SAMPLES
from ...rawsignal import SESSION_COLUMN as _SESSION_COLUMN
from ...rawsignal import TEMPERATURE_COLUMN as _TEMPERATURE_COLUMN
from ...rawsignal import TIME_COLUMN as _TIME_COLUMN
from ...rawsignal import accel_rails as _accel_rails
from ...rawsignal import time_ordered as _time_ordered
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

#: The nearest-sample hold, shared with the E4 adapter through ``timebase``.
align_to_grid = _align_to_grid

#: Composes ``source`` the same way every other adapter does.
compose_source = _compose_source

#: The Avro streams this adapter consumes, by the vendor's own names, and the
#: modality each one feeds. ``steps`` (vendor-derived, and double-counted at
#: overlapping block boundaries), ``systolicPeaks`` (interval-grain, no
#: consumer yet), ``gyroscope`` (never populated) and ``tags`` (empty) are
#: deliberately not here.
STREAM_ACCELEROMETER: str = "accelerometer"
STREAM_TEMPERATURE: str = "temperature"
STREAM_EDA: str = "eda"
STREAM_BVP: str = "bvp"
CONSUMED_STREAMS: tuple[str, ...] = (
    STREAM_ACCELEROMETER,
    STREAM_TEMPERATURE,
    STREAM_EDA,
    STREAM_BVP,
)

#: The rates the device can be configured to, per stream. A deployment's
#: nominal rate per stream is the median of its surviving blocks' measured
#: rates snapped to the nearest entry here (see ``nominal_rate``); the
#: accelerometer's is what ``resample_hz="nominal"``
#: grids that deployment onto, through ``metadata["sampling_frequency_by_session"]``.
#: Device knowledge, not cohort knowledge, which is why it lives here and not
#: in a root's ``dataset_description.json``.
ADMISSIBLE_RATES_HZ: dict[str, tuple[float, ...]] = {
    STREAM_ACCELEROMETER: (32.0, 64.0),
    STREAM_BVP: (64.0,),
    STREAM_EDA: (1.0, 2.0, 3.0, 4.0),
    STREAM_TEMPERATURE: (1.0, 2.0, 3.0, 4.0),
}

#: The sign that turns the Avro ``bvp`` stream the right way up: the adapter
#: emits ``BVP_SIGN * values``. Device knowledge, declared beside
#: ``ADMISSIBLE_RATES_HZ`` for the same reason.
#:
#: Why: the BVP pipeline takes the **maxima** of the cleaned pulse wave as its
#: systolic peaks (NeuroKit2's Elgendi detector, ``sensors/bvp/beats``), which
#: is right on the E4, whose fast systolic upstroke rises. EmbracePlus stores
#: the wave inverted -- its fast systolic edge points down -- so the stored
#: signal's maxima are not the device's own systolic peaks. The device writes
#: its own peaks (``systolicPeaks``) beside the waveform in every file: they
#: are what to check the sign against. Recorded on every deployment's sidecar
#: as ``BvpSign``.
BVP_SIGN: float = -1.0

#: How far (relative) a deployment's median measured rate may sit from an
#: admissible setting and still be read as that setting. 2 % leaves room for a
#: block's corrected rate to sit off its setting, while keeping the
#: admissible settings (a factor of two, or one integer hertz, apart) well
#: separated. The measured medians stay on every sidecar as ``StreamRatesHz``.
RATE_SNAP_TOLERANCE: float = 0.02

#: The one honest value: EmbracePlus ships no per-sample time column.
TIME_AXIS: str = "reconstructed"

#: What the EmbracePlus's temperature channel measures (``calibration.TEMPERATURE_KINDS``): the skin, not the
#: accelerometer's own. Device knowledge, declared once: the metadata carries it to the calibration and to
#: ``temp_avg``'s plausible range, and a build records the range it resolves to (``run._entry.device_settings``).
TEMPERATURE_KIND: str = "skin"

#: Reasons a deployment is refused, as recorded on its sidecar's ``Refused``.
REFUSED_OFFSET_DECREASE: str = "utc_offset_decrease"
REFUSED_NO_ACCELEROMETER: str = "no_accelerometer_block"
REFUSED_RATE_NOT_ADMISSIBLE: str = "sampling_rate_not_admissible"

#: Microseconds per second and nanoseconds per microsecond -- the integers the
#: axis is built from.
US_PER_S: int = 1_000_000
NS_PER_US: int = 1_000


# --- the time axis -----------------------------------------------------------


def build_block_axis(
    timestamp_start_us: int, n_samples: int, rate_hz: float, timezone_offset_s: int
) -> np.ndarray:
    """Reconstruct one block's axis as naive local ``datetime64[ns]``.

    ``timestamp_start_us + round(i * 1e6 / rate_hz)`` in UTC integer
    microseconds, shifted by the file's own UTC offset, scaled to nanoseconds.
    Integer arithmetic throughout apart from the per-sample offset, which is
    at most ~1.8e9 microseconds for a full block and so exact to well under a
    microsecond in float64.

    Parameters
    ----------
    timestamp_start_us : int
        The stream's own ``timestampStart`` for this block, microseconds since
        the Unix epoch, UTC.
    n_samples : int
        Samples in the block.
    rate_hz : float
        The block's own corrected ``samplingFrequency``. Must be positive.
    timezone_offset_s : int
        The file's ``timezone`` field: seconds east of UTC.

    Returns
    -------
    numpy.ndarray
        ``datetime64[ns]``, length ``n_samples``, naive local time.

    Raises
    ------
    ValueError
        If ``rate_hz`` is not positive -- a zero rate is what the device
        writes on its shutdown flush block, and the caller's length floor is
        expected to have removed it before the axis is built.
    """
    if not rate_hz > 0:
        raise ValueError(
            f"a block's sampling rate must be positive to build its axis, got {rate_hz!r}"
        )
    offsets_us = np.round(np.arange(n_samples, dtype="float64") * (US_PER_S / float(rate_hz)))
    utc_us = int(timestamp_start_us) + offsets_us.astype("int64")
    local_us = utc_us + int(timezone_offset_s) * US_PER_S
    return (local_us * NS_PER_US).astype("datetime64[ns]")


def _block_is_kept(block: dict, min_block_s: float) -> bool:
    """Whether a stream block clears the length floor."""
    n = int(block.get("n_samples", 0))
    rate = block.get("sampling_frequency_hz")
    if n <= 0 or rate is None or not rate > 0:
        return False
    return n / float(rate) >= float(min_block_s)


def _stream_blocks(session: dict, stream: str, min_block_s: float) -> dict:
    """Concatenate one stream's surviving blocks across the deployment's files.

    Returns
    -------
    dict
        ``time`` (naive local ``datetime64[ns]``, sorted, unique), ``values``
        (``(n,)`` or ``(n, 3)``), ``n_dropped``, ``n_collided`` (samples
        dropped for sharing an earlier sample's timestamp -- see the module
        docstring), ``rates`` (the surviving blocks' rates), ``scales`` (IMU
        scale per surviving block, accelerometer only), ``count_ranges`` (each
        surviving block's declared ``[digitalMin, digitalMax]``, accelerometer
        only), ``scale`` (that scale
        per surviving *sample*, aligned to ``time``; accelerometer only, else
        ``None``), ``elapsed_ns`` (from the first surviving sample to the last,
        read in UTC, so a change of offset between files adds or removes no
        time; 0 with fewer than two samples), ``present`` (whether any file
        carried the stream at all) and ``n_samples_timed`` (the samples of every
        block with a usable rate, the blocks dropped as too short included).
    """
    times: list[np.ndarray] = []
    values: list[np.ndarray] = []
    rates: list[float] = []
    scales: list[float] = []
    count_ranges: list = []
    sample_scales: list[np.ndarray] = []
    utc_ends_ns: list[tuple[int, int]] = []
    n_dropped = 0
    n_collided = 0
    n_samples_timed = 0
    present = False
    for file in session["files"]:
        block = file["streams"].get(stream)
        if block is None:
            continue
        present = True
        rate = block.get("sampling_frequency_hz")
        if rate is not None and rate > 0:
            n_samples_timed += max(0, int(block.get("n_samples", 0)))
        if not _block_is_kept(block, min_block_s):
            n_dropped += 1
            continue
        n = int(block["n_samples"])
        rate = float(block["sampling_frequency_hz"])
        axis = build_block_axis(
            int(block["timestamp_start_us"]), n, rate, int(file["timezone_offset_s"])
        )
        times.append(axis)
        # The block's first and last samples on UTC, where elapsed time is
        # read: each file's offset shifts only its own axis, so on the local
        # axis a spring-forward between two files reads as an hour recorded.
        offset_ns = int(file["timezone_offset_s"]) * US_PER_S * NS_PER_US
        utc_ends_ns.append(
            (int(axis[0].astype("int64")) - offset_ns, int(axis[-1].astype("int64")) - offset_ns)
        )
        values.append(np.asarray(block["values"]))
        rates.append(rate)
        if stream == STREAM_ACCELEROMETER:
            # THE unit conversion's input: each file's own imuParams scale,
            # carried per sample so a file declaring a different range scales
            # itself -- and so it survives the sort and the collision drop
            # below in step with the samples it belongs to.
            scales.append(float(block["scale_per_count"]))
            sample_scales.append(np.full(n, float(block["scale_per_count"])))
            count_ranges.append(block.get("count_range"))
    scale = None
    if times:
        time = np.concatenate(times)
        data = np.concatenate(values)
        if stream == STREAM_ACCELEROMETER:
            scale = np.concatenate(sample_scales)
        # Files are concatenated in start order, so a stable sort keeps the
        # earlier file's sample first wherever two axes overlap, and the mask
        # then keeps exactly the first sample at each timestamp.
        order = np.argsort(time, kind="stable")
        time = time[order]
        keep = np.concatenate(([True], time[1:] != time[:-1]))
        n_collided = int(keep.size - keep.sum())
        time = time[keep]
        data = data[order][keep]
        if scale is not None:
            scale = scale[order][keep]
    else:
        time = np.zeros(0, dtype="datetime64[ns]")
        data = np.zeros((0, 3) if stream == STREAM_ACCELEROMETER else 0)
        if stream == STREAM_ACCELEROMETER:
            scale = np.zeros(0)
    return {
        "time": time,
        "values": data,
        "n_dropped": n_dropped,
        "n_collided": n_collided,
        "rates": rates,
        "scales": scales,
        "count_ranges": count_ranges,
        "scale": scale,
        "elapsed_ns": (
            max(end for _, end in utc_ends_ns) - min(start for start, _ in utc_ends_ns)
            if utc_ends_ns
            else 0
        ),
        "present": present,
        "n_samples_timed": n_samples_timed,
    }


def _rate_summary(rates: list[float]) -> dict | None:
    if not rates:
        return None
    arr = np.asarray(rates, dtype="float64")
    return {
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "n_blocks": int(arr.size),
    }


def nominal_rate(
    rates: list[float], admissible: tuple[float, ...], tolerance: float
) -> float | None:
    """Snap a stream's measured block rates to the device setting they came from.

    The rule: the median of ``rates`` (one per surviving block, so the
    shutdown-flush blocks the length floor removed never enter it), snapped to
    the nearest value in ``admissible`` when it sits within ``tolerance``
    (relative to that value) of it. The median rather than the mean because a
    single mis-reported block must not move the answer; a snap rather than a
    rounding because the device has a short list of settings and a rate off
    every one of them is a fact to refuse on, not to round away.

    Parameters
    ----------
    rates : list of float
        The surviving blocks' corrected ``samplingFrequency`` values, in Hz.
    admissible : tuple of float
        The settings the device offers for this stream (``ADMISSIBLE_RATES_HZ``).
    tolerance : float
        Maximum relative distance from the snapped value (``RATE_SNAP_TOLERANCE``).

    Returns
    -------
    float or None
        The admissible rate, or ``None`` when ``rates`` is empty (no surviving
        block: nothing to derive from) or when the median is further than
        ``tolerance`` from every admissible value (the deployment is then
        refused as ``REFUSED_RATE_NOT_ADMISSIBLE``).
    """
    if not rates:
        return None
    median = float(np.median(np.asarray(rates, dtype="float64")))
    nearest = min(admissible, key=lambda value: abs(median - value))
    if abs(median - nearest) / nearest <= float(tolerance):
        return float(nearest)
    return None


def _offset_decrease(files: list[dict]) -> dict | None:
    """The first file whose UTC offset is below its predecessor's, or ``None``."""
    previous = None
    for file in files:
        offset = int(file["timezone_offset_s"])
        if previous is not None and offset < previous["offset"]:
            return {
                "path": file.get("path"),
                "from_offset_s": previous["offset"],
                "to_offset_s": offset,
            }
        previous = {"offset": offset}
    return None


# --- metadata ----------------------------------------------------------------


def derive_metadata(session: dict) -> dict:
    """Build one deployment's sidecar from its files and its index row.

    The EmbracePlus analogue of ``datasets/e4/adapt.derive_metadata``, carrying
    the same key names wherever the fact is the same one so the QC JSON has one
    shape across cohorts, plus the deployment-specific facts.

    Parameters
    ----------
    session : dict
        One entry as ``fetch.fetch_deployment`` returns it.

    Returns
    -------
    dict
        ``StartTime``, ``SamplingFrequency`` (the accelerometer's nominal
        rate, **derived** for this deployment by ``nominal_rate``),
        ``AchievedSamplingFrequency`` (``None``: a reconstructed axis is
        exact by construction), ``TimeAxis``, ``DeviceID`` (the serial),
        ``ReadErrors`` (``None``), ``ManufacturersModelName``,
        ``RecordingTimezone`` (``None`` -- the files carry offsets, never a
        zone; see ``UtcOffsetsS``), ``accelRange``, ``DeploymentId``, ``Code``,
        ``ParticipantId``, ``Reconciliation``, ``NFiles``,
        ``DurationHours`` (from the first surviving accelerometer sample to
        the last, in UTC), ``UtcOffsetsS``, ``NBlocksDropped`` (per stream),
        ``NSamplesCollided`` (per stream: samples dropped for sharing an
        earlier sample's reconstructed timestamp at a block boundary),
        ``StreamRatesHz`` (measured, per stream), ``StreamNominalRatesHz``
        (derived, per stream; ``None`` where no block survived or none
        snapped), ``StreamEndOffsetsS``,
        ``FirmwareVersion``, ``TemperatureResampling``,
        ``EdaTemperatureResampling``, ``EdaSamplingFrequency``,
        ``BvpSamplingFrequency``, ``EmptyStreams``, and ``Refused`` -- ``None``
        for a deployment that adapts, else the reason.

    Raises
    ------
    ValueError
        If the session dict carries no ``min_block_s`` or no files.
    """
    return _sidecar(session, _all_blocks(session))


def _all_blocks(session: dict) -> dict[str, dict]:
    if "min_block_s" not in session or session["min_block_s"] is None:
        raise ValueError(
            f"session {session.get('session_id')!r}: the session dict carries no "
            "'min_block_s'. The length floor decides which blocks exist and has no "
            "default; fetch.fetch_subject(min_block_s=...) stamps it on every session."
        )
    if not session.get("files"):
        raise ValueError(f"session {session.get('session_id')!r} has no files")
    floor = float(session["min_block_s"])
    return {stream: _stream_blocks(session, stream, floor) for stream in CONSUMED_STREAMS}


def _sidecar(session: dict, blocks: dict[str, dict]) -> dict:
    files = session["files"]
    deployment = session.get("deployment") or {}
    acc = blocks[STREAM_ACCELEROMETER]

    nominal = {
        stream: nominal_rate(b["rates"], ADMISSIBLE_RATES_HZ[stream], RATE_SNAP_TOLERANCE)
        for stream, b in blocks.items()
    }

    decrease = _offset_decrease(files)
    refused = None
    if decrease is not None:
        refused = REFUSED_OFFSET_DECREASE
    elif acc["time"].size == 0:
        refused = REFUSED_NO_ACCELEROMETER
    elif any(b["rates"] and nominal[stream] is None for stream, b in blocks.items()):
        # A stream with surviving blocks whose median matches no device
        # setting. Any consumed stream refuses: a device whose rates are not
        # ones we know is not trusted at all.
        refused = REFUSED_RATE_NOT_ADMISSIBLE

    end_offsets: dict[str, float | None] = {}
    if acc["time"].size:
        acc_end = acc["time"][-1].astype("int64")
        for stream, block in blocks.items():
            if block["time"].size == 0:
                end_offsets[stream] = None
            else:
                end_offsets[stream] = round(
                    float((block["time"][-1].astype("int64") - acc_end) / 1e9), 3
                )
    else:
        end_offsets = {stream: None for stream in blocks}

    scale = _agreed_scalar(acc["scales"])
    accel_range = _agreed_scalar(
        [float(f["imu_params"]["physicalMax"]) for f in files if f.get("imu_params")]
    )
    # Elapsed recording time, read on UTC as the index's duration_h is, never
    # on the local axis a spring-forward stretches by an hour.
    duration_h = float(acc["elapsed_ns"] / 3.6e12)

    return {
        "StartTime": pd.Timestamp(acc["time"][0]).isoformat() if acc["time"].size else None,
        # The accelerometer's derived nominal rate: what this deployment is
        # re-gridded onto. None only when refused (no block, or no setting).
        "SamplingFrequency": nominal[STREAM_ACCELEROMETER],
        # A reconstructed axis is exact at every sample by construction; the
        # measured per-block rates sit in StreamRatesHz.
        "AchievedSamplingFrequency": None,
        "TimeAxis": TIME_AXIS,
        "DeviceID": _first_present(files, "device_sn") or deployment.get("device_sn"),
        "ReadErrors": None,
        "ManufacturersModelName": _first_present(files, "device_model"),
        # The files carry a UTC offset per file and never a zone name, so no
        # IANA zone can be reported and the DST check downstream cannot run.
        # The offsets are on the next key.
        "RecordingTimezone": None,
        "UtcOffsetsS": sorted({int(f["timezone_offset_s"]) for f in files}),
        "UtcOffsetDecrease": decrease,
        "accelRange": accel_range,
        "ScalePerCount": scale,
        # The accelerometer's rails, from the surviving blocks' imuParams.
        **accel_rails_of(acc["count_ranges"], scale),
        "DeploymentId": session.get("session_id"),
        "Code": deployment.get("code"),
        "ParticipantId": session.get("participant_id"),
        "Reconciliation": _none_if_na(deployment.get("reconciliation")),
        "NFiles": len(files),
        "DurationHours": round(duration_h, 4),
        "NBlocksDropped": {stream: int(b["n_dropped"]) for stream, b in blocks.items()},
        "NSamplesCollided": {stream: int(b["n_collided"]) for stream, b in blocks.items()},
        "StreamRatesHz": {stream: _rate_summary(b["rates"]) for stream, b in blocks.items()},
        # Measured beside derived: a refused deployment shows which stream
        # failed to snap (None here, its median still on the key above).
        "StreamNominalRatesHz": nominal,
        "StreamEndOffsetsS": end_offsets,
        "FirmwareVersion": _first_present(files, "fw_version"),
        "TemperatureResampling": None,
        "EdaSamplingFrequency": nominal[STREAM_EDA],
        "BvpSamplingFrequency": nominal[STREAM_BVP],
        # The sign the bvp values were multiplied by (BVP_SIGN). A store built
        # before the polarity was corrected has no such key.
        "BvpSign": BVP_SIGN,
        "EdaTemperatureResampling": None,
        # Streams every file carried but none survived the floor -- distinct
        # from a stream not read at all (rate None above) and from one with
        # samples.
        "EmptyStreams": sorted(
            stream for stream, b in blocks.items() if b["present"] and b["time"].size == 0
        ),
        "Refused": refused,
    }


def _first_present(files: list[dict], key: str):
    for file in files:
        value = file.get(key)
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            return value
    return None


def _none_if_na(value):
    return None if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)) else value


def _agreed_scalar(values: list[float]) -> float | None:
    """The one value every entry agrees on, else ``None`` (never zero)."""
    distinct = {repr(v) for v in values}
    return float(values[0]) if len(distinct) == 1 else None


def accel_rails_of(count_ranges: list, scale: float | None) -> dict:
    """The accelerometer's rails, from the files' own ``imuParams``.

    Each file declares the counts its accelerometer reports, ``digitalMin`` to
    ``digitalMax`` (``materialize._avro.imu_count_range``), and the adapter
    scales a count by ``scale`` (``ScalePerCount``, ``physicalMax /
    digitalMax``), so the rails are those two counts at that scale and the step
    at them one count: for a file declaring -32768 and 32768 counts and
    16 g, -16 and +16 g, at 1/2048 g a count.

    Parameters
    ----------
    count_ranges : list
        Each surviving accelerometer block's ``[digitalMin, digitalMax]``, or
        ``None`` where its file declares none.
    scale : float or None
        The deployment's agreed g per count; ``None`` when its blocks disagree.

    Returns
    -------
    dict
        ``rawsignal.accel_rails``'s ``accel_rails_g`` and ``accel_lsb_g``, both
        ``None`` when the files disagree on the counts, a file declares none,
        the counts do not straddle zero, or the scale is unknown: then the
        saturation check reports "not run" rather than guessing.
    """
    unknown = {_ACCEL_RAILS_KEY: None, _ACCEL_LSB_KEY: None}
    agreed = {repr(c): c for c in count_ranges}
    if scale is None or len(agreed) != 1:
        return unknown
    counts = next(iter(agreed.values()))
    if counts is None:
        return unknown
    low, high = counts
    if not low < 0 < high:
        return unknown
    return _accel_rails(int(low), int(high), float(scale))


# --- one deployment ----------------------------------------------------------


def adapt_session(session: dict) -> dict:
    """Adapt one fetched deployment into its modality frames plus a sidecar.

    Parameters
    ----------
    session : dict
        One entry as ``fetch.fetch_deployment`` returns it: ``deployment``,
        ``files``, ``session_id``, ``participant_id``, ``dataset_acronym``,
        ``min_block_s``.

    Returns
    -------
    dict
        ``{"signal": pd.DataFrame | None, "extra": dict, "sidecar": dict,
        "session_id": str, "no_sample_reasons": dict}``.

        ``signal`` is the **accelerometer** frame -- ``time``, ``session_id``,
        ``x``, ``y``, ``z`` in g and ``temperature`` held onto the same axis --
        or ``None`` when the deployment is refused (``sidecar["Refused"]`` says
        why). ``extra`` holds ``"eda"`` (``time``, ``session_id``, ``eda``, and
        ``temperature`` **on the EDA axis**) and ``"bvp"`` (``time``,
        ``session_id``, ``bvp``) where those streams survived; each on its own
        axis at its own rate. ``no_sample_reasons`` says, for skin conductance
        and the pulse wave read and with no block left, why
        (``rawsignal.NO_SAMPLE_REASONS_KEY``): ``rawsignal.NO_SAMPLES`` when no
        block held a sample at a usable rate, ``rawsignal.NO_LONG_BLOCK`` when
        blocks did and none of those was as long as ``min_block_s``; empty for a refused
        deployment.
    """
    blocks = _all_blocks(session)
    sidecar = _sidecar(session, blocks)
    session_id = session.get("session_id")
    if sidecar["Refused"] is not None:
        return {"signal": None, "extra": {}, "sidecar": sidecar, "session_id": session_id, "no_sample_reasons": {}}

    acc = blocks[STREAM_ACCELEROMETER]
    counts = np.asarray(acc["values"], dtype="float64")
    if counts.ndim != 2 or counts.shape[1] != 3:
        raise ValueError(
            f"session {session_id!r}: the accelerometer stream must hold three "
            f"columns (x, y, z), got shape {counts.shape}"
        )
    # THE unit conversion: each file's own imuParams scale, per sample, built
    # beside the samples in ``_stream_blocks`` so the two cannot misalign.
    accel = counts * acc["scale"][:, None]
    time = acc["time"]

    signal = pd.DataFrame({name: accel[:, i] for i, name in enumerate(ACCEL_COLUMNS)})
    signal.insert(0, TIME_COLUMN, time)
    signal.insert(1, SESSION_COLUMN, pd.array([session_id] * len(signal), dtype="string"))

    temp = blocks[STREAM_TEMPERATURE]
    temp_time = None
    if temp["time"].size:
        temp_time = temp["time"]
        aligned, resampling = align_to_grid(temp_time, np.asarray(temp["values"], dtype="float64"), time)
        signal[TEMPERATURE_COLUMN] = aligned
        sidecar["TemperatureResampling"] = resampling
    elif temp["present"]:
        warnings.warn(
            f"{session.get('participant_id')}/{session_id}: no temperature block survived, "
            "so the session has no temperature.",
            stacklevel=2,
        )
    else:
        warnings.warn(
            f"{session.get('participant_id')}/{session_id}: no temperature stream was read, so the "
            "session has no temperature.",
            stacklevel=2,
        )

    # A signal the run asked for (its stream was read) with no block left: the deployment is processed without
    # it, and said so, as for temperature, with why: no block held a sample, or none was long enough to keep. A
    # stream not read (a sensor left out of the run) says nothing.
    reasons: dict[str, str] = {}
    for stream, modality, signal_words, columns in (
            (STREAM_EDA, MODALITY_EDA, "skin conductance", "eda_* columns are"),
            (STREAM_BVP, MODALITY_BVP, "pulse wave", "hr_avg, bvp_quality_mean and prv_* are")):
        if blocks[stream]["present"] and not blocks[stream]["time"].size:
            # Samples at a usable rate, all in blocks shorter than min_block_s; else no block held a usable sample.
            reasons[modality] = _NO_LONG_BLOCK if blocks[stream]["n_samples_timed"] else _NO_SAMPLES
            why = ("its blocks at a usable rate were all shorter than min_block_s"
                   if reasons[modality] == _NO_LONG_BLOCK
                   else "no block of it held a sample at a usable rate")
            warnings.warn(
                f"session {session_id!r}: no {signal_words} block survived ({why}), so this session is "
                f"processed without its {signal_words}: its {columns} empty.",
                stacklevel=2,
            )

    extra: dict[str, pd.DataFrame] = {}
    eda = blocks[STREAM_EDA]
    if eda["time"].size:
        frame = _scalar_frame(eda["time"], np.asarray(eda["values"], dtype="float64"), EDA_COLUMN, session_id)
        if temp_time is not None:
            aligned_eda_temp, eda_temp_resampling = align_to_grid(
                temp_time, np.asarray(temp["values"], dtype="float64"), eda["time"]
            )
            frame[TEMPERATURE_COLUMN] = aligned_eda_temp
            sidecar["EdaTemperatureResampling"] = eda_temp_resampling
        extra[MODALITY_EDA] = frame
    bvp = blocks[STREAM_BVP]
    if bvp["time"].size:
        # Turned the right way up (BVP_SIGN): the pipeline's systolic peaks are
        # the pulse wave's maxima, and this device stores the wave inverted.
        extra[MODALITY_BVP] = _scalar_frame(
            bvp["time"], BVP_SIGN * np.asarray(bvp["values"], dtype="float64"), BVP_COLUMN, session_id
        )

    return {"signal": signal, "extra": extra, "sidecar": sidecar, "session_id": session_id,
            "no_sample_reasons": reasons}


def _scalar_frame(time: np.ndarray, values: np.ndarray, column: str, session_id) -> pd.DataFrame:
    frame = pd.DataFrame({column: values})
    frame.insert(0, TIME_COLUMN, time)
    frame.insert(1, SESSION_COLUMN, pd.array([session_id] * len(frame), dtype="string"))
    return frame


# --- one participant ---------------------------------------------------------


def adapt_subject(sessions: list[dict]):
    """Adapt every deployment of one participant into one raw signal table.

    Deployments are concatenated in chronological order so the table reads as
    one time-ordered series, but each row keeps its ``session_id`` -- the
    deployment id -- because the deployment is the unit the *pipeline* runs
    on: calibration fits one sphere per deployment, and a participant's
    deployments can be weeks apart and on different serials.

    A refused deployment (a UTC offset that decreases, no accelerometer
    block over the floor, or a stream whose measured rate snaps to no
    admissible setting) is **dropped with a warning and kept on the
    sidecar list** with its reason, so the quality record names it; the
    participant's other deployments still adapt. Only when every deployment
    is refused does this raise.

    Parameters
    ----------
    sessions : list of dict
        As ``fetch.fetch_subject`` returns, in any order.

    Returns
    -------
    tuple
        ``(frames, metadata)``: ``frames`` is ``{"accelerometer": ..., "eda":
        ..., "bvp": ...}`` (or the accelerometer frame alone when no other
        stream survived), and ``metadata`` carries ``sessions`` (every
        sidecar, refused ones included), ``n_sessions_refused``,
        ``dataset_acronym``, ``device_model``, ``source``, ``participant_id``,
        ``sampling_frequency_by_session`` (each kept deployment's derived
        accelerometer rate, keyed by ``session_id``), ``time_axis``,
        ``accel_range_g``, ``accel_rails_g`` and ``accel_lsb_g``
        (:func:`accel_rails_of`), ``timezone`` (always ``None``: offsets, not a
        zone), ``utc_offsets_s``, ``read_errors``,
        ``stream_sampling_frequency`` and ``no_sample_reasons`` (each kept
        deployment's from :func:`adapt_session`, keyed by ``session_id``,
        those with nothing to say left out).

    Raises
    ------
    ValueError
        If ``sessions`` is empty.
    provenance.ParticipantRefused
        If every deployment was refused: a decision, which a batched run records
        rather than retries.
    """
    if not sessions:
        raise ValueError("no sessions to adapt")

    adapted = [adapt_session(s) for s in sessions]
    sidecars = [a["sidecar"] for a in adapted]
    refused = [a for a in adapted if a["signal"] is None]
    kept = [a for a in adapted if a["signal"] is not None]
    if refused:
        warnings.warn(
            f"{len(refused)} of {len(adapted)} session(s) refused and dropped: "
            + ", ".join(f"{a['session_id']} ({a['sidecar']['Refused']})" for a in refused)
            + ". Each is named in the quality record; the participant's other sessions are still processed.",
            stacklevel=2,
        )
    if not kept:
        raise ParticipantRefused(
            "every session of this participant was refused: "
            + ", ".join(f"{a['session_id']} ({a['sidecar']['Refused']})" for a in refused)
        )

    # A deployment's temperature is that deployment's alone. Where only some
    # carry it, pd.concat pads the others' rows with NaN, and the pipeline
    # reads a deployment whose temperature holds no value as one without
    # temperature (sensors_extraction._session_signal): its temp_avg and its
    # quality record's temperature entries are empty, and the others keep
    # theirs. `adapt_session` has already warned, per deployment.
    combined = _time_ordered(pd.concat([a["signal"] for a in kept], ignore_index=True))

    # A deployment without skin conductance or the pulse wave leaves its channels empty and the stream is kept
    # for the rest; `adapt_session` has already warned, per deployment.
    extra: dict[str, pd.DataFrame] = {}
    for modality in (MODALITY_EDA, MODALITY_BVP):
        if not any(modality in a["extra"] for a in kept):
            continue
        frame = pd.concat([a["extra"][modality] for a in kept if modality in a["extra"]], ignore_index=True)
        extra[modality] = _time_ordered(frame)

    kept_sidecars = [a["sidecar"] for a in kept]
    accel_range = _agreed_value(kept_sidecars, "accelRange")
    device_model = _agreed_value(kept_sidecars, "ManufacturersModelName")
    acronym = _agreed_value(sessions, "dataset_acronym")
    participant_id = _agreed_value(sessions, "participant_id")
    offsets = sorted({int(o) for s in kept_sidecars for o in s["UtcOffsetsS"]})

    metadata = {
        "sessions": sidecars,
        "n_sessions_refused": len(refused),
        "dataset_acronym": None if acronym is None else str(acronym),
        "device_model": None if device_model is None else str(device_model),
        "source": compose_source(acronym, device_model),
        "participant_id": None if participant_id is None else str(participant_id),
        # Per kept deployment (a refused one has no signal to re-grid), each
        # its own derived rate: one person's deployments may be configured
        # differently, and each is re-gridded at its own.
        "sampling_frequency_by_session": _value_by_session(
            [a["session_id"] for a in kept], kept_sidecars, "SamplingFrequency"
        ),
        "time_axis": TIME_AXIS,
        # Device knowledge: the EmbracePlus temperature is skin temperature,
        # not the accelerometer's own, so calibration drops its temperature
        # term (calibration.TEMPERATURE_KINDS).
        "temperature_kind": TEMPERATURE_KIND,
        "accel_range_g": None if accel_range is None else float(accel_range),
        # The accelerometer's rails (accel_rails_of), the one value every kept
        # deployment agrees on, else None.
        _ACCEL_RAILS_KEY: _agreed_value(kept_sidecars, _ACCEL_RAILS_KEY),
        _ACCEL_LSB_KEY: _agreed_value(kept_sidecars, _ACCEL_LSB_KEY),
        # No zone: each file carries a UTC offset, and the local axis was
        # built from it. Downstream the DST check cannot run and says so.
        "timezone": None,
        "utc_offsets_s": offsets,
        "read_errors": None,
        # Descriptive only (the E4 rule): what the pipeline grids onto is
        # sampling_frequency_by_session above. None where the kept
        # deployments disagree, never an invented single value.
        "stream_sampling_frequency": _stream_rates(kept_sidecars, extra),
        # Why a kept deployment holds no sample of a sensor asked for (rawsignal.NO_SAMPLE_REASONS_KEY): the
        # pipeline writes it into the session's quality record.
        _NO_SAMPLE_REASONS_KEY: {str(a["session_id"]): a["no_sample_reasons"] for a in kept
                                 if a["no_sample_reasons"]},
    }
    if not extra:
        return combined, metadata
    return {MODALITY_ACCELEROMETER: combined, **extra}, metadata


def _stream_rates(kept_sidecars: list[dict], extra: dict) -> dict:
    """Nominal Hz per emitted modality where every kept deployment agrees; ``None`` otherwise."""
    rates = {MODALITY_ACCELEROMETER: _agreed_value(kept_sidecars, "SamplingFrequency")}
    for modality, key in ((MODALITY_EDA, "EdaSamplingFrequency"), (MODALITY_BVP, "BvpSamplingFrequency")):
        if modality in extra:
            rates[modality] = _agreed_value(kept_sidecars, key)
    return {m: None if v is None else float(v) for m, v in rates.items()}


__all__ = [
    "ADMISSIBLE_RATES_HZ",
    "BVP_SIGN",
    "CONSUMED_STREAMS",
    "RATE_SNAP_TOLERANCE",
    "REFUSED_NO_ACCELEROMETER",
    "REFUSED_OFFSET_DECREASE",
    "REFUSED_RATE_NOT_ADMISSIBLE",
    "TEMPERATURE_KIND",
    "TIME_AXIS",
    "accel_rails_of",
    "adapt_session",
    "adapt_subject",
    "align_to_grid",
    "build_block_axis",
    "compose_source",
    "derive_metadata",
    "nominal_rate",
]
