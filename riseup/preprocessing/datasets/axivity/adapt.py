"""Axivity adapter: read device output -> the raw signal table. **Pure, no I/O.**

The scientific half of the Axivity adapter, and deliberately the half that touches
nothing outside its arguments: no file reads, no
network, no credentials, no workbench. Everything that needs a filesystem lives
in ``fetch.py``; everything here is a function of its inputs, so the whole
module is exercisable from ``synthetic.py`` with no ``.cwa`` present.

That split is not bookkeeping. Without it a fixture has to enter the pipeline
further downstream than the real data does, and therefore tests a code path the
real data never takes -- worse than having no fixture at all.

This is a **raw-sensor** pathway, so ``adapt_subject`` stops at the raw signal
table. It does not run the accelerometer pipeline and
it does not write anything: the pipeline's parameters (epoch length, non-wear
method, calibration settings) belong to the *analysis*, not to the dataset, and
persistence belongs to ``io/canonical.py``.

The folder's identifier IS the canonical one
--------------------------------------------
``participant_id`` is the ``sub-XX`` label, verbatim -- ``"sub-001"``, not
``1``. The identifier is a ``string``, so there is nothing to bridge.

The time axis is recorded, never reconstructed
----------------------------------------------
The reader hands back the timestamps the device actually recorded, and this
module moves that index into a ``time`` column unchanged. A device's sampling
interval can wander, so no single rate describes it, and
``StartTime + arange(n)/fs`` then drifts from the times the device recorded
over a long recording.

On this direct path that failure mode **cannot occur at all**: there is no
serialize-and-reload step between the device read and the pipeline, so nothing
ever has the opportunity to rebuild the clock. ``SamplingFrequency`` is
therefore reported as the device's *nominal* configured rate -- what
``resampling.py`` targets and what ``skdh`` is told -- with the achieved rate
kept as ``AchievedSamplingFrequency`` for provenance only.
"""

import warnings

import numpy as np
import pandas as pd

from ...rawsignal import ACCEL_LSB_KEY as _ACCEL_LSB_KEY
from ...rawsignal import ACCEL_RAILS_KEY as _ACCEL_RAILS_KEY
from ...rawsignal import SESSION_COLUMN as _SESSION_COLUMN
from ...rawsignal import TIME_COLUMN as _TIME_COLUMN
from ...rawsignal import accel_rails as _accel_rails
from ...rawsignal import time_ordered as _time_ordered
from ...provenance import ParticipantRefused
from ...provenance import agreed_value as _single_or_none
from ...provenance import compose_source as _compose_source
from ...provenance import value_by_session as _value_by_session

#: The raw signal table's column contract, re-exported so this module's callers
#: -- and the tests that pin its output shape -- keep a single name to import.
#: The definitions live in ``rawsignal.py`` because they are a contract with two
#: ends: this adapter writes them and ``sensors_extraction.py`` reads them. That
#: module imports nothing, so it does not compromise this one's purity; see its
#: docstring, and ``SESSION_COLUMN`` in particular for why a session is the unit
#: the pipeline runs on.
TIME_COLUMN: str = _TIME_COLUMN
SESSION_COLUMN: str = _SESSION_COLUMN

#: Channels this adapter passes through, in order. Anything else the reader
#: returns is outside the contract and is dropped with a warning rather than
#: silently carried along -- except :data:`IGNORED_CHANNELS`.
KNOWN_CHANNELS: tuple[str, ...] = ("x", "y", "z", "temperature")

#: Channels a reader may return that this adapter discards, silently.
#: Axivity's ambient-light channel is one: the ``.cwa`` reader leaves it out,
#: and a reader that returned it would otherwise name the same expected channel
#: in a warning on every subject of every run, which teaches the reader to
#: ignore warnings. A channel in neither list still warns: an unexpected column
#: is worth a line, an expected one is not.
IGNORED_CHANNELS: tuple[str, ...] = ("light",)

#: Declared on the direct path unconditionally -- see the module docstring.
TIME_AXIS: str = "recorded"

#: What an Axivity's temperature channel measures (``calibration.TEMPERATURE_KINDS``): the device's own, the
#: quantity van Hees autocalibration's temperature term models. Device knowledge, declared once: the metadata
#: carries it, and a build records the ``temp_avg`` range it resolves to (``run._entry.device_settings``).
TEMPERATURE_KIND: str = "device"

#: Bits per axis of an AX3's *packed* data: Open Movement's AX3 FAQ, "AX3
#: packed data uses the sensor in a 10-bits per axis mode", whatever the range.
#: Unpacked data is the sensor at full resolution (AX3) or 16 bits (AX6), one
#: stored unit per count either way.
PACKED_BITS: int = 10

#: The largest count a 16-bit unpacked value can hold, in magnitude.
_UNPACKED_HALF_SPAN: int = 1 << 15


def accel_rails_of(info: dict) -> dict:
    """An Axivity's accelerometer rails, from the fields its ``.cwa`` file records.

    A reading is a whole number of counts, two's complement, across the range the
    device was set to (``AccelRange``, +/-r g), so the rails are ``-r`` and one
    count short of ``+r``. What a count is depends on how the file stores it
    (Open Movement's ``cwa.h`` and AX3 FAQ):

    - **unpacked**: one stored unit (``AccelUnit``, ``1 / 2 ** (8 + n)`` g). An
      AX3 at full resolution is 1/256 g at every range (10 to 13 bits for +/-2 to
      +/-16 g), an AX6 16 bits across its range: at +/-8 g, 1/4096 g, rails
      -8.000 and +7.99976 g;
    - **packed** (AX3 only): the sensor's 10-bit mode, so ``2r / 2**10`` g per
      count whatever the range: at +/-8 g, 1/64 g, rails -8.000 and +7.984 g.

    Parameters
    ----------
    info : dict
        A read's summary, as ``cwa_reader.read_cwa`` returns it: ``AccelRange``,
        ``AccelUnit`` and ``AccelPacking``.

    Returns
    -------
    dict
        ``rawsignal.accel_rails``'s ``accel_rails_g`` and ``accel_lsb_g``, both
        ``None`` when a field is missing (the file's blocks disagree, an old
        format records no range, a reader that reports none) or the fields do
        not describe a whole number of counts: then the rails are unknown, and
        the saturation check reports "not run" rather than guessing.
    """
    unknown = {_ACCEL_RAILS_KEY: None, _ACCEL_LSB_KEY: None}
    span, unit, packing = info.get("AccelRange"), info.get("AccelUnit"), info.get("AccelPacking")
    if span is None or unit is None or packing is None:
        return unknown
    span, unit = float(span), float(unit)
    if packing == "packed":
        half_span = 1 << (PACKED_BITS - 1)
        step = span / half_span
    elif packing == "unpacked":
        counts = span / unit
        half_span = int(round(counts))
        step = unit
        if half_span != counts or half_span > _UNPACKED_HALF_SPAN:
            return unknown
    else:
        return unknown
    if half_span < 1 or step <= 0:
        return unknown
    return _accel_rails(-half_span, half_span - 1, step)


def derive_metadata(data: pd.DataFrame, info: dict) -> dict:
    """Derive device-level metadata from a read's frame and summary.

    Parameters
    ----------
    data : pd.DataFrame
        Signal frame indexed by naive local timestamp, as
        ``sensors/accelerometer/readers.read_raw_signal`` returns.
    info : dict
        The reader's own per-file summary (``SampleRate``, ``DeviceID``,
        ``ReadErrors``,...).

    Returns
    -------
    dict
        ``StartTime``, ``SamplingFrequency`` (nominal),
        ``AchievedSamplingFrequency``, ``TimeAxis``, ``DeviceID``,
        ``ReadErrors``, ``TemperatureConversion``, and the accelerometer's
        rails, ``accel_rails_g`` and ``accel_lsb_g`` (:func:`accel_rails_of`).

    Notes
    -----
    ``ReadErrors`` is the reader's own count of corrupt blocks it left out of
    the frame (for a ``.cwa``, ``cwa_reader.read_cwa``'s block checks) -- the
    only file-integrity signal in this pipeline. It is surfaced in
    ``sensors_extraction.extract_epochs``'s ``provenance["qc"]``.

    The rails come from the file's own fields, never from ``meta.json``'s
    ``accelRange``: the file records the range each block was recorded at and
    how its counts are stored, which a sidecar can only restate. A sidecar
    that contradicts the file's range is refused
    (:func:`refuse_a_contradicted_range`).
    """
    if data.empty:
        raise ValueError("cannot derive metadata from an empty signal frame")

    nominal_fs = float(info["SampleRate"])
    if len(data) > 1:
        elapsed_s = (data.index[-1] - data.index[0]).total_seconds()
        achieved_fs = (len(data) - 1) / elapsed_s if elapsed_s > 0 else nominal_fs
    else:
        achieved_fs = nominal_fs

    return {
        "StartTime": data.index[0].isoformat(),
        "SamplingFrequency": nominal_fs,
        "AchievedSamplingFrequency": achieved_fs,
        "TimeAxis": TIME_AXIS,
        "DeviceID": info.get("DeviceID"),
        "ReadErrors": info.get("ReadErrors"),
        "TemperatureConversion": info.get("TemperatureConversion"),
        **accel_rails_of(info),
    }


def reconcile_metadata(device_meta: dict, sidecar_meta: dict) -> dict:
    """Merge device-derived metadata with the session's own ``meta.json``.

    Precedence rule (the dataset-root contract): for any key present in both
    with differing values, the **device-derived value wins**, and a warning
    names the field and both conflicting values -- never silently picking one.
    Keys unique to either dict pass through unchanged.

    Parameters
    ----------
    device_meta : dict
        From :func:`derive_metadata`.
    sidecar_meta : dict
        The session's ``meta.json`` contents.

    Returns
    -------
    dict
        Union of both, device values taking precedence on conflicts.
    """
    merged = dict(sidecar_meta)
    for key, device_value in device_meta.items():
        if key in merged and merged[key] != device_value:
            warnings.warn(
                f"metadata conflict for {key!r}: device-derived value "
                f"{device_value!r} overrides meta.json value {merged[key]!r}",
                stacklevel=2,
            )
        merged[key] = device_value
    return merged


def refuse_a_contradicted_range(sidecar: dict, info: dict, *, session: str) -> None:
    """Refuse a session whose ``meta.json`` declares a range its file contradicts.

    ``accelRange`` (+/-g) in ``meta.json`` is compared with the range the
    file records (``info["AccelRange"]``, from the blocks' rate codes,
    ``cwa_reader.read_cwa``). The two must be the same number. A gate does not
    repair: which one is wrong is the study's to find out, so the participant
    is refused rather than one value chosen. Nothing is compared when either is
    absent (the sidecar does not declare one, or the file's blocks disagree).

    Parameters
    ----------
    sidecar : dict
        The session's ``meta.json``.
    info : dict
        The read's summary.
    session : str
        The session, named in the message.

    Raises
    ------
    riseup.preprocessing.provenance.ParticipantRefused
        The values differ, or ``accelRange`` is not a number.
    """
    declared, recorded = sidecar.get("accelRange"), info.get("AccelRange")
    if declared is None or recorded is None:
        return
    try:
        agrees = float(declared) == float(recorded)
    except (TypeError, ValueError):
        agrees = False
    if not agrees:
        raise ParticipantRefused(
            f"{session}: meta.json declares accelRange {declared!r}, and the file records a range of "
            f"+/-{float(recorded):g} g. Correct accelRange in meta.json (or the file, if it is the "
            "wrong recording), then build again with --overwrite."
        )


def _session_column(session_id, n: int) -> pd.api.extensions.ExtensionArray:
    """``session_id`` on each of ``n`` rows, as the ``string`` column the raw signal table carries.

    Filled in place: ``[session_id] * n`` would hold a list of ``n`` references
    on the way, and ``np.full`` with a string makes a new string object per row.
    """
    values = np.empty(n, dtype=object)
    values.fill(session_id)
    return pd.array(values, dtype="string")


def adapt_session(session: dict) -> dict:
    """Adapt one fetched session into a signal frame plus its sidecar.

    Parameters
    ----------
    session : dict
        One entry as ``fetch.fetch_session`` returns it: ``data`` (frame
        indexed by timestamp), ``info`` (reader summary), ``sidecar``
        (``meta.json`` contents), and optionally ``session_id``.

    Returns
    -------
    dict
        ``{"signal": pd.DataFrame, "sidecar": dict, "session_id": str | None}``.
        ``signal`` has a ``time`` column first, :data:`SESSION_COLUMN` second,
        then whichever of :data:`KNOWN_CHANNELS` the device provided.

    Raises
    ------
    riseup.preprocessing.provenance.ParticipantRefused
        ``meta.json``'s ``accelRange`` differs from the range the file
        records (:func:`refuse_a_contradicted_range`).
    """
    data, info = session["data"], session["info"]
    sidecar = session.get("sidecar") or {}
    refuse_a_contradicted_range(
        sidecar, info, session=str(info.get("Filename") or session.get("session_id") or "the session")
    )

    extra = [c for c in data.columns if c not in KNOWN_CHANNELS and c not in IGNORED_CHANNELS]
    if extra:
        warnings.warn(
            f"dropping columns outside the channel contract: {sorted(extra)}",
            stacklevel=2,
        )
    channels = [c for c in KNOWN_CHANNELS if c in data.columns]

    signal = data[channels].reset_index(drop=True)
    # The session column first and the time column last, each put in front: the
    # caller holds the reader's frame until this returns, so the column built
    # last sets the peak, and the time column costs least to build. The same
    # table either way.
    signal.insert(0, SESSION_COLUMN, _session_column(session.get("session_id"), len(signal)))
    signal.insert(0, TIME_COLUMN, data.index.to_numpy(dtype="datetime64[ns]"))

    return {
        "signal": signal,
        "sidecar": reconcile_metadata(derive_metadata(data, info), sidecar),
        "session_id": session.get("session_id"),
    }


#: ``provenance.agreed_value`` under the name this module has always used: the
#: one value every session agrees on, else ``None``, applied uniformly to
#: sampling rate, dynamic range, time axis and timezone. The definition moved
#: to ``provenance.py`` so the E4 adapter and
#: this one reduce sidecars by one rule rather than two that differed.

#: Re-exported so existing callers -- and the ``sensors/accelerometer`` and
#: ``tables`` docstrings that name ``datasets/axivity/adapt.compose_source`` --
#: keep working. The definition moved to ``riseup/preprocessing/provenance.py``
#: when AoU needed the identical string built from a different device source; a
#: second copy would have been a second set of rules.
#:
#: This pathway passes ``device_model=None`` for both "the sidecars declare no
#: model" and "the sessions disagree", because ``agreed_value`` collapses them.
#: Both yield the acronym alone, so nothing changes here. The ``model_absent``
#: state exists for AoU, where the two are measurably different and the
#: distinction is material.
compose_source = _compose_source


def adapt_subject(sessions: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Adapt every session of one subject into a single raw signal table.

    Sessions are concatenated in chronological order, so the table reads as one
    time-ordered series per person -- but each row keeps its
    :data:`SESSION_COLUMN`, because a session is the unit the *pipeline* runs
    on. The two statements are not in tension: ordering is presentational,
    grouping is scientific. Calibration in particular estimates a per-deployment
    offset, so pooling sessions recorded weeks apart (possibly on different
    devices) would fit one sphere to several devices.

    Session identity does **not** stop here. It is carried onto
    every canonical row as ``session_id``, so a block of rows can be traced back
    to the ``participants`` row describing that deployment. It is descriptive
    provenance and never part of a uniqueness key -- ``epochs`` stays unique on
    ``(participant_id, timestamp)``, which is what catches two deployments
    overlapping in time. Natural gaps between sessions still appear as gaps in
    ``time``.

    Parameters
    ----------
    sessions : list of dict
        As ``fetch.fetch_subject`` returns, in any order -- the result is
        sorted by time regardless.

    Returns
    -------
    tuple
        ``(signal, metadata)``. ``signal`` is the time-ordered raw signal
        table. ``metadata`` carries ``sessions`` (each reconciled sidecar, in
        read order), ``sampling_frequency_by_session`` (each session's
        nominal rate, keyed by ``session_id``), ``time_axis``, ``accel_range_g``,
        ``accel_rails_g``, ``accel_lsb_g``,
        ``timezone``, ``read_errors``, ``dataset_acronym``, ``device_model``
        and ``source`` -- the last being :func:`compose_source` of the two
        before it, and what ``extract_epochs`` stamps on every canonical row
        unless the caller overrides it.

    Raises
    ------
    ValueError
        If ``sessions`` is empty.

    Notes
    -----
    The ``(signal, metadata)`` pair this returns is the contract
    ``sensors_extraction.extract_epochs`` consumes -- every raw-sensor adapter emits the
    same shape, which is what keeps the pipeline dataset-agnostic.
    """
    if not sessions:
        raise ValueError("no sessions to adapt")

    adapted = [adapt_session(s) for s in sessions]

    # An optional channel that only SOME sessions carry cannot survive the
    # concat honestly: pd.concat pads the sessions that lack it with NaN, and
    # the result then claims a channel it half-has. Downstream that is worse
    # than not having it at all -- `"temperature" in raw.columns` reads True,
    # so extract_epochs takes the temperature path, and qc.flag_out_of_range
    # scores a 50%-missing channel as 0.0 out-of-range (NaN comparisons are
    # False), i.e. perfectly clean. Same "absence looks like data" failure the
    # tso_detected placeholder was.
    #
    # Resolved the way agreed_value resolves disagreeing metadata: sessions
    # that disagree have no single value, so the channel is dropped and the
    # subject takes the device-agnostic path. Conservative degradation, and
    # loudly -- never a silent half-column.
    optional = set(KNOWN_CHANNELS) - {"x", "y", "z"}
    for channel in sorted(optional):
        carrying = [channel in a["signal"].columns for a in adapted]
        if any(carrying) and not all(carrying):
            warnings.warn(
                f"sessions disagree on the {channel!r} channel "
                f"({sum(carrying)} of {len(carrying)} carry it); dropping it for this "
                "subject rather than emitting a partly-NaN column that would read as "
                "present. Processing continues without it.",
                stacklevel=2,
            )
            for a in adapted:
                a["signal"] = a["signal"].drop(columns=[channel], errors="ignore")

    combined = _time_ordered(pd.concat([a["signal"] for a in adapted], ignore_index=True))

    sidecars = [a["sidecar"] for a in adapted]
    accel_range = _single_or_none(sidecars, "accelRange")
    zone = _single_or_none(sidecars, "RecordingTimezone")
    read_errors = [s.get("ReadErrors") for s in sidecars]
    # Promoted out of the raw sidecars so `source` has a named input rather
    # than a dict lookup nobody downstream knows to make. Collapsed across
    # sessions the same way every other cross-session fact is: disagreement
    # means no single value, so the model half of `source` simply drops.
    device_model = _single_or_none(sidecars, "ManufacturersModelName")
    acronym = _single_or_none(sessions, "dataset_acronym")

    metadata = {
        "sessions": sidecars,
        "dataset_acronym": None if acronym is None else str(acronym),
        "device_model": None if device_model is None else str(device_model),
        # The provenance string every canonical row carries. Composed here, in
        # the pure half, so it is testable with no data access -- and so a
        # caller that overrides it is visibly overriding something the dataset
        # already knows about itself.
        "source": compose_source(acronym, device_model),
        # Per session, never per subject: one person may wear the device at
        # one rate in one deployment and another in the next, and each session is
        # re-gridded at its own rate. Read from each .cwa header
        # (derive_metadata), which wins over meta.json.
        "sampling_frequency_by_session": _value_by_session(
            [a["session_id"] for a in adapted], sidecars, "SamplingFrequency"
        ),
        "time_axis": _single_or_none(sidecars, "TimeAxis"),
        # Device knowledge: an Axivity's temperature is the device's own, the
        # quantity van Hees autocalibration's temperature term models
        # (calibration.TEMPERATURE_KINDS).
        "temperature_kind": TEMPERATURE_KIND,
        "accel_range_g": None if accel_range is None else float(accel_range),
        # The accelerometer's rails, from each .cwa's own fields
        # (accel_rails_of): the one value every session agrees on, else None,
        # so sessions recorded at different ranges have their saturation
        # reported as not checked.
        _ACCEL_RAILS_KEY: _single_or_none(sidecars, _ACCEL_RAILS_KEY),
        _ACCEL_LSB_KEY: _single_or_none(sidecars, _ACCEL_LSB_KEY),
        "timezone": None if zone is None else str(zone),
        # None means "unknown", never "zero": one session missing the field
        # makes the subject-level sum meaningless, not clean.
        "read_errors": (
            None if any(e is None for e in read_errors) else int(np.sum(read_errors))
        ),
        # How the reader converted the device's temperature reading to degC
        # (readers.CWA_TEMPERATURE_CONVERSION), for the quality record.
        "temperature_conversion": _single_or_none(sidecars, "TemperatureConversion"),
    }
    return combined, metadata

