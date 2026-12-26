"""Reader for Axivity ``.cwa`` files (AX3 and AX6). numpy only.

:func:`read_cwa` turns a ``.cwa`` file into the unprocessed signal frame the
raw-sensor route starts from: acceleration in g and the device temperature in
degC, indexed by the device's own naive local time. It reads and nothing else:
no calibration, no non-wear, no resampling.

Where the rules come from
-------------------------
The Open Movement project publishes the format and a reference converter:

- the format: ``Docs/ax3/cwa.h`` and ``Docs/ax3/ax3-technical.md`` (the file
  layout, the packed sample format, the scale codes, the packed timestamp, the
  checksum, the temperature conversion);
- the reference converter: ``Software/AX3/cwa-convert/c/main.c`` and its
  ``cwa.h`` (how a block's samples are timed, :func:`block_times`, and which
  axes of a sample are acceleration);
- https://github.com/digitalinteraction/openmovement (now
  ``openmovementproject/openmovement``), at commit
  ``bd451a4cd608d67a7ba5bbb3bb9389ec27d14c08``;
- BSD 2-Clause licence, Copyright (c) 2009-2026, Newcastle University (UK) and
  Open Movement project contributors (``Software/LICENSE.TXT``). RISE UP's
  ``NOTICE`` file carries the notice.

The block layout (:data:`_BLOCK`) restates the specification, and the timing
arithmetic restates the converter's, operation for operation, in numpy.

Why this package reads the format itself: the permissive reader it installs,
``skdh.io.ReadCwa`` (scikit-digital-health 0.17.15), was checked and not
adopted. It writes one sample past the end of its output arrays on every read,
and it cannot place in time a file whose first or last data block is corrupt.
The format is small and fully specified.

The reader was checked against ``actipy.read_device``, which the stores built
before it were read with, by comparing outputs only (it shares no code with
actipy): the same samples, the same times and the same count of read errors on
every sample of the recordings and synthetic files compared. Three of its
rules are there for that agreement and are not in the converter: times cut to
whole milliseconds, samples that do not move time forward left out, and the
way such samples add to ``ReadErrors``.

The file
--------
A header of 1,024 bytes (``"MD"``), then 512-byte blocks. A data block
(``"AX"``) holds, little-endian:

- the device's clock at one sample of the block (a packed
  year-month-day-hour-minute-second value) and the index of the sample that
  time belongs to (``timestampOffset``);
- the sample-rate code (``3200 / 2 ** (15 - (code & 15))`` Hz, and the
  accelerometer's range, ``16 >> (code >> 6)`` g either way), the number of
  axes and the packing format, the number of samples;
- the raw light and temperature readings. The temperature's low 10 bits
  convert to degC as ``raw * 75 / 256 - 50``
  (``readers.axivity_temperature_c``); the top three bits of the light field
  are the acceleration scale ``n``: one raw unit is ``1 / 2 ** (8 + n)`` g;
- the samples: either one 32-bit word per sample (three signed 10-bit values
  and a 2-bit exponent) or 16-bit signed values per axis (3 axes:
  acceleration; 6: gyroscope then acceleration; 9: gyroscope, acceleration,
  magnetometer);
- a checksum: the block's 256 16-bit words sum to zero.

What the reader returns
-----------------------
``{"data": frame, "info": dict}``. ``frame`` has the columns ``x``, ``y``,
``z`` (float32, g) and ``temperature`` (float32, degC, one reading per block,
repeated on each of its samples), in file order, on a naive, strictly
increasing ``DatetimeIndex`` named ``time``. The light channel, the gyroscope
and the magnetometer are not returned. ``info`` holds ``DeviceID`` (the
header's 16-bit device id; an AX6's full serial number also has an upper
word, which is not included), ``SampleRate`` (Hz, of the last block read, or
of the header when no block is), ``ReadErrors``, ``TemperatureConversion``,
``Filename``, and the three fields the accelerometer's rails are worked out from
(``datasets/axivity/adapt.accel_rails_of``): ``AccelRange`` (the range in g, from
the rate code), ``AccelUnit`` (g per stored unit, ``1 / 2 ** (8 + n)``) and
``AccelPacking`` (``"packed"`` or ``"unpacked"``). Each is the one value every
block read agrees on, else ``None``; ``AccelRange`` is also ``None`` for the old
format, whose rate code (0) holds no range.

Which blocks are read
---------------------
- **An unreadable data block is dropped and counted.** A data block is
  unreadable when its 256 words do not sum to zero (a corrupt block), when its
  clock is no real date and time, when its format is none of the above, when
  it declares more samples than it can hold, or when the file ends inside it.
  It is left out of the frame, plays no part in the timing of the blocks
  around it, and adds one to ``info["ReadErrors"]``.
- A block that is not a data block (another packet type, or unwritten space)
  is skipped and not counted.

How samples are timed
---------------------
In seconds since the Unix epoch (:func:`block_times`):

- **A block's own start** is its clock's whole second minus
  ``timestampOffset / rate``. The fraction of a second a block also records
  describes the same instant and is not needed.
- **A block's end** is its own start plus ``samples / rate``.
- **A block starts where the block before it ended** unless its own start is
  :data:`CONTINUITY_TOLERANCE_S` or more after that end; then it starts at its
  own start, and the frame shows the gap. So a recording has no gap or overlap
  at a block boundary unless the device's clock says time jumped ahead.
- **Samples are spread evenly** from the block's start to its end: sample
  ``k`` of ``n`` is at ``start + k * (end - start) / n``.
- Each time is cut down to a whole millisecond.
- **A sample that is not later than every sample before it is left out**
  (above 1,000 Hz two samples can share a millisecond; a block squeezed
  between a late predecessor and its own clock can run backwards). Every
  ``SampleRate`` such samples, counted where a time fails to exceed the one
  just before it and rounded up, add one to ``info["ReadErrors"]``.

The arithmetic is the converter's, single precision where it uses single
precision, because the last bit decides the millisecond of a sample that falls
on a millisecond boundary.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

#: Size of a block, and of the unit its checksum covers.
BLOCK_BYTES: int = 512
#: ``"MD"``: the header block. ``"AX"``: a data block. Little-endian.
HEADER_MAGIC: int = 0x444D
DATA_MAGIC: int = 0x5841
#: Bytes of sample data in a block.
SAMPLE_BYTES: int = 480

#: The packing formats (low nibble of ``numAxesBPS``): one 32-bit word per
#: sample, or one 16-bit value per axis.
PACKED: int = 0
UNPACKED: int = 2

#: A block starts at its own clock time, not at the end of the block before
#: it, when its own start is this many seconds or more after that end.
CONTINUITY_TOLERANCE_S: float = 1.0

#: Blocks handled at a time: bounds the temporary arrays, changes no result.
_CHUNK_BLOCKS: int = 16_384

#: One 512-byte data block (``cwa.h``).
_BLOCK = np.dtype([
    ("header", "<u2"),       # "AX"
    ("length", "<u2"),       # 508
    ("fraction", "<u2"),     # top bit set: 15-bit fraction of a second
    ("session", "<u4"),
    ("sequence", "<u4"),
    ("timestamp", "<u4"),    # packed YYYYYYMM MMDDDDDh hhhhmmmm mmssssss
    ("light", "<u2"),        # AAAGGGLL LLLLLLLL: accel scale, gyro scale, light
    ("temperature", "<u2"),  # low 10 bits
    ("events", "u1"),
    ("battery", "u1"),
    ("rate", "u1"),          # rate code; 0 = old format
    ("format", "u1"),        # high nibble: axes; low nibble: packing
    ("offset", "<i2"),       # sample index the timestamp belongs to
    ("count", "<u2"),        # samples in the block
    ("samples", "u1", (SAMPLE_BYTES,)),
    ("checksum", "<u2"),
])
assert _BLOCK.itemsize == BLOCK_BYTES


def rate_hz(code) -> np.ndarray:
    """Sample rate in Hz of a rate code: ``3200 / 2 ** (15 - (code & 15))``."""
    code = np.asarray(code, dtype=np.int64)
    return 3200.0 / (1 << (15 - (code & 0x0F))).astype(np.float64)


def range_g(code) -> np.ndarray:
    """The accelerometer's range in g (+/-) of a rate code: ``16 >> (code >> 6)``."""
    code = np.asarray(code, dtype=np.int64)
    return (16 >> (code >> 6)).astype(np.float64)


def _agreed(values: np.ndarray):
    """The one value every entry holds, else ``None`` (also for no entry)."""
    distinct = np.unique(values)
    return distinct[0].item() if len(distinct) == 1 else None


def timestamp_s(packed) -> np.ndarray:
    """Whole seconds since the Unix epoch of a packed CWA timestamp, read as naive time.

    The bit pattern is ``YYYYYYMM MMDDDDDh hhhhmmmm mmssssss``, the year counted
    from 2000.
    """
    # The package's one length of a day; imported here so reading a file does not
    # load the windowing layer with the reader.
    from riseup.preprocessing.windowing.dense import SECONDS_PER_DAY

    v = np.asarray(packed, dtype=np.int64)
    year = ((v >> 26) & 0x3F) + 2000
    month = (v >> 22) & 0x0F
    day = (v >> 17) & 0x1F
    # Days since 1970-01-01 of a proleptic Gregorian date (years counted from March).
    y = year - (month <= 2)
    era = y // 400
    year_of_era = y - era * 400
    day_of_year = (153 * (month + np.where(month > 2, -3, 9)) + 2) // 5 + day - 1
    day_of_era = year_of_era * 365 + year_of_era // 4 - year_of_era // 100 + day_of_year
    days = era * 146097 + day_of_era - 719468
    return days * SECONDS_PER_DAY + ((v >> 12) & 0x1F) * 3600 + ((v >> 6) & 0x3F) * 60 + (v & 0x3F)


def timestamp_is_valid(packed) -> np.ndarray:
    """Whether a packed CWA timestamp is a real date and time of day."""
    v = np.asarray(packed, dtype=np.int64)
    year = ((v >> 26) & 0x3F) + 2000
    month = (v >> 22) & 0x0F
    day = (v >> 17) & 0x1F
    leap = ((year % 4 == 0) & (year % 100 != 0)) | (year % 400 == 0)
    days_in_month = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31, 0, 0, 0])[month]
    days_in_month = days_in_month + ((month == 2) & leap)
    return ((month >= 1) & (month <= 12) & (day >= 1) & (day <= days_in_month)
            & (((v >> 12) & 0x1F) <= 23) & (((v >> 6) & 0x3F) <= 59) & ((v & 0x3F) <= 59))


def checksum_ok(blocks: np.ndarray) -> np.ndarray:
    """Whether each 512-byte block's 256 little-endian 16-bit words sum to zero.

    Parameters
    ----------
    blocks : numpy.ndarray
        ``uint8`` whose size is a whole number of blocks.
    """
    words = blocks.reshape(-1).view("<u2").reshape(-1, BLOCK_BYTES // 2)
    ok = np.empty(len(words), dtype=bool)
    for lo in range(0, len(words), _CHUNK_BLOCKS):
        chunk = words[lo:lo + _CHUNK_BLOCKS]
        ok[lo:lo + len(chunk)] = (chunk.sum(axis=1, dtype=np.uint32) & 0xFFFF) == 0
    return ok


def capacity(format_byte) -> np.ndarray:
    """How many samples a block of this ``numAxesBPS`` can hold; 0 for a format that is not read.

    Read: the packed format with three axes, and the unpacked format with
    three axes or more.
    """
    format_byte = np.asarray(format_byte, dtype=np.int64)
    axes, packing = format_byte >> 4, format_byte & 0x0F
    out = np.zeros(format_byte.shape, dtype=np.int64)
    out[(packing == PACKED) & (axes == 3)] = SAMPLE_BYTES // 4
    unpacked = (packing == UNPACKED) & (axes >= 3)
    out[unpacked] = SAMPLE_BYTES // (2 * axes[unpacked])
    return out


def accel_first_axis(axes: int) -> int:
    """Where acceleration starts among an unpacked sample's axes: after the gyroscope when there is one."""
    return 3 if axes >= 6 else 0


def block_times(whole_s: np.ndarray, offset: np.ndarray, rate: np.ndarray,
                count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and length of each block, in float64 Unix seconds.

    The arithmetic of Open Movement's ``cwa-convert``. With ``freq`` and the
    quantities marked ``f32`` in single precision, the rest in double:

    - ``behind = f32(-offset / freq)``: how far the block's first sample is
      from the clock's whole second, split into whole seconds
      (``floor(behind)``) and a fraction in ``[0, 1)`` (``f32``);
    - own start ``= (whole_s + floor(behind)) + fraction``;
    - end ``= own start + f32(count / freq)``;
    - start ``=`` the end of the block before, unless the own start is
      :data:`CONTINUITY_TOLERANCE_S` or more after it (the first block starts
      at its own start).

    Parameters
    ----------
    whole_s, offset, rate, count : numpy.ndarray
        Per block read, in file order: the clock's whole seconds
        (:func:`timestamp_s`), ``timestampOffset``, the rate in Hz, the number
        of samples.

    Returns
    -------
    start, span : numpy.ndarray
        Sample ``k`` of the ``n`` in block ``i`` is at
        ``start[i] + k * span[i] / n`` seconds.
    """
    freq = rate.astype(np.float32)
    behind = -(offset.astype(np.float32) / freq)
    whole = np.floor(behind)
    own = (whole_s.astype(np.float64) + whole.astype(np.float64)) + (behind - whole).astype(np.float64)
    end = own + (count.astype(np.float32) / freq).astype(np.float64)
    start = own.copy()
    if len(own) > 1:
        continues = (own[1:] - end[:-1]) < CONTINUITY_TOLERANCE_S
        start[1:] = np.where(continues, end[:-1], own[1:])
    return start, end - start


def _decode_packed(samples: np.ndarray) -> np.ndarray:
    """Raw acceleration, int32 ``(blocks, 120, 3)``, of packed sample data.

    Each little-endian 32-bit word is ``eezzzzzz zzzzyyyy yyyyyyxx xxxxxxxx``:
    three signed 10-bit values, each shifted left by the exponent ``e``.
    """
    words = np.ascontiguousarray(samples).view("<u4").astype(np.int32, copy=False)
    exponent = (words >> 30) & 0x3
    out = np.empty(words.shape + (3,), dtype=np.int32)
    for axis, shift in enumerate((22, 12, 2)):
        out[..., axis] = ((words << shift) >> 22) << exponent
    return out


def _decode_unpacked(samples: np.ndarray, axes: int) -> np.ndarray:
    """Raw acceleration, int16 ``(blocks, 480 // (2 * axes), 3)``, of 16-bit sample data."""
    per_block = SAMPLE_BYTES // (2 * axes)
    values = np.ascontiguousarray(samples)[:, :per_block * 2 * axes].view("<i2")
    values = values.reshape(len(samples), per_block, axes)
    first = accel_first_axis(axes)
    return values[:, :, first:first + 3]


def read_cwa(path: Path) -> dict:
    """Read an Axivity ``.cwa`` file into an unprocessed signal frame.

    Parameters
    ----------
    path : Path
        The ``.cwa`` file.

    Returns
    -------
    dict
        ``{"data": pandas.DataFrame, "info": dict}``. ``data`` has float32
        ``x``, ``y``, ``z`` (g) and ``temperature`` (degC) on a naive,
        strictly increasing ``DatetimeIndex`` named ``time``, in whole
        milliseconds. ``info`` has ``DeviceID``, ``SampleRate``,
        ``ReadErrors``, ``TemperatureConversion`` and ``Filename``. The module
        docstring gives every rule.

    Raises
    ------
    ValueError
        The file does not start with a CWA header.
    """
    path = Path(path)
    raw = _open(path)
    try:
        data, info = _read(raw, _header_bytes(raw, path))
    finally:
        del raw
    return {"data": data, "info": {"Filename": str(path), **info}}


def read_span(path: Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """When a ``.cwa`` recording starts and ends by the device's clock, reading two blocks.

    The start is the first readable data block's own start and the end the last
    readable data block's own end (:func:`block_times`, each block taken
    alone), cut down to a whole millisecond. Only the header and those two
    blocks are read (a few more where the first or last is unreadable), not
    the samples, so the cost does not grow with the file. A block is readable
    by the rules :func:`read_cwa` applies.

    :func:`read_cwa`'s frame starts at the same instant. Its last sample lies
    within a second of the end, unless the device wrote its samples faster
    than its clock ran: each block then starts where the one before it ended,
    which moves the frame's later times on (:func:`block_times`).

    Parameters
    ----------
    path : Path
        The ``.cwa`` file.

    Returns
    -------
    tuple of pandas.Timestamp, or None
        ``(start, end)``, naive, as the frame's times are; ``None`` when the
        file holds no readable data block.

    Raises
    ------
    ValueError
        The file does not start with a CWA header.
    """
    path = Path(path)
    raw = _open(path)
    try:
        header_bytes = _header_bytes(raw, path)
        n_blocks = (len(raw) - header_bytes) // BLOCK_BYTES
        body = raw[header_bytes:header_bytes + n_blocks * BLOCK_BYTES]
        first = _readable_at_edge(body, forward=True)
        last = None if first is None else _readable_at_edge(body, forward=False)
    finally:
        del raw
    if first is None:
        return None
    start, _ = block_times(*first)
    last_start, last_span = block_times(*last)
    return _whole_millisecond(start[0]), _whole_millisecond(last_start[0] + last_span[0])


#: Blocks :func:`read_span` examines at a time from either end of a file.
_SPAN_CHUNK_BLOCKS: int = 16


def _open(path: Path) -> np.ndarray:
    """The file's bytes, mapped rather than read; refused when too short to hold a header."""
    if path.stat().st_size < 4:
        raise ValueError(_not_cwa(path))
    return np.memmap(path, dtype=np.uint8, mode="r")


def _not_cwa(path: Path) -> str:
    return f"{path.name}: not a CWA file (it does not start with a whole 'MD' header block)"


def _header_bytes(raw: np.ndarray, path: Path) -> int:
    """The length of the file's ``"MD"`` header, which the data blocks follow."""
    magic, length = (int(v) for v in np.frombuffer(bytes(raw[:4]), dtype="<u2"))
    header_bytes = length + 4
    if magic != HEADER_MAGIC or header_bytes % BLOCK_BYTES or header_bytes > len(raw):
        raise ValueError(_not_cwa(path))
    return header_bytes


def _data_blocks(body: np.ndarray) -> dict[str, np.ndarray]:
    """Which of these whole 512-byte blocks are data blocks, what is read of each, and which are readable.

    The one statement of the module docstring's "Which blocks are read" for
    the blocks a file holds whole. ``at`` places the data blocks among
    ``body``'s blocks; then, per data block: the rate code, the rate in Hz, the
    offset, the number of samples, and whether it is readable.
    """
    blocks = body.view(_BLOCK)
    at = np.flatnonzero(np.asarray(blocks["header"]) == DATA_MAGIC)
    rate_code = np.asarray(blocks["rate"])[at]
    offset = np.asarray(blocks["offset"])[at].astype(np.int64)
    # The old format (rate code 0) keeps the rate in Hz where the offset now is.
    old = rate_code == 0
    rate = np.where(old, offset.astype(np.float64), rate_hz(rate_code))
    offset = np.where(old, 0, offset)
    count = np.asarray(blocks["count"])[at].astype(np.int64)
    room = capacity(np.asarray(blocks["format"])[at])
    readable = (checksum_ok(body)[at]
                & timestamp_is_valid(np.asarray(blocks["timestamp"])[at])
                & (room > 0) & (count <= room) & (rate > 0))
    return {"at": at, "rate_code": rate_code, "rate": rate, "offset": offset, "count": count,
            "readable": readable}


def _readable_at_edge(body: np.ndarray, *, forward: bool):
    """:func:`block_times`' arguments for the first (or, not ``forward``, the last) readable data block.

    ``None`` when there is none. The blocks are examined
    :data:`_SPAN_CHUNK_BLOCKS` at a time from that end of the file.
    """
    n_blocks = len(body) // BLOCK_BYTES
    edges = range(0, n_blocks, _SPAN_CHUNK_BLOCKS) if forward else range(n_blocks, 0, -_SPAN_CHUNK_BLOCKS)
    for edge in edges:
        lo, hi = (edge, min(edge + _SPAN_CHUNK_BLOCKS, n_blocks)) if forward else (max(edge - _SPAN_CHUNK_BLOCKS, 0), edge)
        chunk = np.asarray(body[lo * BLOCK_BYTES:hi * BLOCK_BYTES])
        fields = _data_blocks(chunk)
        found = np.flatnonzero(fields["readable"])
        if len(found):
            i = found[0] if forward else found[-1]
            stamp = chunk.view(_BLOCK)["timestamp"][fields["at"][i]]
            return (timestamp_s(np.array([stamp])), fields["offset"][i:i + 1],
                    fields["rate"][i:i + 1], fields["count"][i:i + 1])
    return None


def _whole_millisecond(seconds: float) -> pd.Timestamp:
    """Unix seconds as a naive timestamp, cut down to a whole millisecond as the frame's times are."""
    return pd.Timestamp(int(math.floor(seconds * 1e3)), unit="ms")


def _read(raw: np.ndarray, header_bytes: int) -> tuple[pd.DataFrame, dict]:
    """The frame and the read summary of a CWA file's bytes."""
    # Imported here so that the format registry can import this module when it loads.
    from riseup.preprocessing.sensors.accelerometer.readers import (
        ACCEL_CHANNELS,
        CWA_TEMPERATURE_CONVERSION,
        TEMPERATURE_CHANNEL,
        axivity_temperature_c,
    )

    header = bytes(raw[:header_bytes])
    device_id = int(np.frombuffer(header, dtype="<u2", count=1, offset=5)[0])
    sample_rate = float(rate_hz(header[36]))

    n_blocks = (len(raw) - header_bytes) // BLOCK_BYTES
    body = raw[header_bytes:header_bytes + n_blocks * BLOCK_BYTES]
    blocks = body.view(_BLOCK)
    tail = bytes(raw[header_bytes + n_blocks * BLOCK_BYTES:][:2])

    fields = _data_blocks(body)
    data_at, rate_code, rate = fields["at"], fields["rate_code"], fields["rate"]
    offset, count, readable = fields["offset"], fields["count"], fields["readable"]
    # A file cut inside a data block: that block cannot be read either.
    unreadable = int((~readable).sum()) + int(tail == DATA_MAGIC.to_bytes(2, "little"))
    keep, rate, offset, count = data_at[readable], rate[readable], offset[readable], count[readable]
    if len(keep):
        sample_rate = float(rate[-1])

    start, span = block_times(timestamp_s(np.asarray(blocks["timestamp"])[keep]), offset, rate, count)
    format_byte = np.asarray(blocks["format"])[keep]
    # One raw unit is 1 / 2 ** (8 + n) g, n the top three bits of the light field.
    scale = (np.asarray(blocks["light"])[keep] >> 13).astype(np.int64)
    unit = np.float32(1.0) / (1 << (8 + scale)).astype(np.float32)
    temperature = axivity_temperature_c(np.asarray(blocks["temperature"])[keep] & 0x3FF)

    # What the accelerometer's rails are worked out from, each the one value
    # every block read agrees on. The old format's rate code (0) holds no range.
    kept_code = rate_code[readable]
    accel_range = None if (kept_code == 0).any() else _agreed(range_g(kept_code))
    accel_scale = _agreed(scale)
    packing = _agreed(format_byte & 0x0F)

    first_row = np.zeros(len(keep) + 1, dtype=np.int64)
    np.cumsum(count, out=first_row[1:])
    n_samples = int(first_row[-1])
    columns = (*ACCEL_CHANNELS, TEMPERATURE_CHANNEL)
    values = np.empty((n_samples, len(columns)), dtype=np.float32)
    time = np.empty(n_samples, dtype=np.int64)  # milliseconds, then nanoseconds
    not_later = 0  # times that do not exceed the one just before them
    last_ms = None

    for lo in range(0, len(keep), _CHUNK_BLOCKS):
        hi = min(lo + _CHUNK_BLOCKS, len(keep))
        rows = slice(int(first_row[lo]), int(first_row[hi]))
        n = count[lo:hi]
        width = int(n.max())
        if width == 0:
            continue
        k = np.arange(width, dtype=np.float64)
        # Blocks are full in a normal recording; a short one is cut by this mask.
        used = None if (n == width).all() else k[None, :] < n[:, None]

        with np.errstate(divide="ignore", invalid="ignore"):
            seconds = start[lo:hi, None] + k[None, :] * span[lo:hi, None] / n[:, None].astype(np.float64)
        seconds = seconds.ravel() if used is None else seconds[used]
        millis = np.floor(seconds * 1e3).astype(np.int64)
        time[rows] = millis
        not_later += int((np.diff(millis) <= 0).sum()) + int(last_ms is not None and millis[0] <= last_ms)
        last_ms = int(millis[-1])

        accel = np.zeros((hi - lo, width, 3), dtype=np.float32)
        samples = blocks["samples"][keep[lo:hi]]
        chunk_format = format_byte[lo:hi]
        for fmt in np.unique(chunk_format):
            of_format = np.flatnonzero(chunk_format == fmt)
            if int(fmt) & 0x0F == PACKED:
                decoded = _decode_packed(samples[of_format])
            else:
                decoded = _decode_unpacked(samples[of_format], int(fmt) >> 4)
            shared = min(width, decoded.shape[1])
            accel[of_format, :shared] = decoded[:, :shared]
        accel *= unit[lo:hi, None, None]
        values[rows, :3] = accel.reshape(-1, 3) if used is None else accel[used]

        block_temperature = np.broadcast_to(temperature[lo:hi, None], (hi - lo, width))
        values[rows, 3] = block_temperature.ravel() if used is None else block_temperature[used]

    if not_later:
        # Keep a sample only if it is later than every sample before it.
        later = np.ones(n_samples, dtype=bool)
        later[1:] = time[1:] > np.maximum.accumulate(time)[:-1]
        values, time = values[later], time[later]

    time *= 1_000_000
    index = pd.DatetimeIndex(time.view("datetime64[ns]"), name="time", copy=False)
    data = pd.DataFrame(values, index=index, columns=list(columns), copy=False)
    info = {
        "DeviceID": device_id,
        "SampleRate": sample_rate,
        "ReadErrors": unreadable + math.ceil(not_later / sample_rate),
        "TemperatureConversion": CWA_TEMPERATURE_CONVERSION,
        "AccelRange": None if accel_range is None else float(accel_range),
        "AccelUnit": None if accel_scale is None else 1.0 / (1 << (8 + int(accel_scale))),
        "AccelPacking": {PACKED: "packed", UNPACKED: "unpacked"}.get(packing),
    }
    return data, info
