"""Empatica E4: arrays in physical units -> the CSV bytes the device exports. **Pure.**

The E4 pathway's fixture generator, the writer beside ``fetch.py``'s reader.
It returns bytes and writes nothing; whoever calls it decides where the bytes
go. What it writes is the E4's own export, so a file made here is one the real
reader parses (``fetch.read_stream``), and the tests read every stream back
through it.

The format, one headerless CSV per stream::

    row 0     the session start, UNIX seconds UTC     1738612800.000000
    row 1     the sample rate, Hz                      4.000000
    rows 2+   the samples, one per row                 33.21

``ACC`` repeats rows 0 and 1 across its three columns, joined by ``", "``, and
holds signed integer counts of 1/64 g (``adapt.ACC_LSB_PER_G``), one sample
``x,y,z`` per row; the scalar streams hold one value per row at the precision
the device writes (:data:`DECIMALS`). The forms are those of the TIMEBASE
release's files, including ``BVP``'s two-decimal start. Line ends are LF and
the text is ASCII.

The values are written exactly: a scalar stream's value is rounded half to
even onto its decimal grid and printed from that integer, never through a
platform's ``printf``, so the same arrays give the same bytes on every
operating system.

Where the files sit is the generic layout of the dataset-root contract
(``sourcedata/<participant_id>/<session_id>/wearable/<stream>.csv``, lowercase
names as a release lays them out): :func:`session_files`.
"""

import typing as t

import numpy as np

from riseup.preprocessing import schema
from riseup.preprocessing.datasets import layout

from . import adapt
from . import fetch

#: Each raw stream's native rate, Hz: what the device records at, and what row
#: 1 of its file says. The keys are the streams the pathway reads
#: (``fetch.DEFAULT_STREAMS``). The adapter's declaration (``adapt.RATES_HZ``),
#: re-exported, so the format's writer and its reader hold one value.
RATES_HZ: dict[str, float] = adapt.RATES_HZ

#: Decimal places of a scalar stream's samples, as the device writes them.
#: ``ACC`` holds integer counts and is not listed.
DECIMALS: dict[str, int] = {"BVP": 2, "EDA": 6, "TEMP": 2}

#: Decimal places of row 0, the session start. Every stream's is six but
#: ``BVP``'s, which the device writes with two.
START_DECIMALS: dict[str, int] = {"ACC": 6, "BVP": 2, "EDA": 6, "TEMP": 6}

#: Decimal places of row 1, the rate, in every stream.
RATE_DECIMALS: int = 6

#: How ``ACC`` joins its three repeated header values. Its samples are joined
#: by a bare comma.
ACC_HEADER_SEPARATOR: str = ", "


def acc_counts(acc_g: np.ndarray) -> np.ndarray:
    """Acceleration in g -> the device's integer counts, clipped to its rails.

    ``round(g * adapt.ACC_LSB_PER_G)``, half to even, clipped to
    ``[adapt.ACC_COUNT_MIN, adapt.ACC_COUNT_MAX]``: the 8-bit reading saturates
    at -2.000 g and +1.984 g, as the device does.

    Parameters
    ----------
    acc_g : numpy.ndarray
        ``(n, 3)`` acceleration, g, finite.

    Returns
    -------
    numpy.ndarray
        ``(n, 3)`` ``int64`` counts of 1/64 g.

    Raises
    ------
    ValueError
        If the array is not ``(n, 3)`` or holds a value that is not finite.
    """
    acc_g = np.asarray(acc_g, dtype="float64")
    if acc_g.ndim != 2 or acc_g.shape[1] != 3:
        raise ValueError(f"acceleration must be (n, 3), got shape {acc_g.shape}")
    if not np.isfinite(acc_g).all():
        raise ValueError("acceleration holds a value that is not finite")
    counts = np.rint(acc_g * adapt.ACC_LSB_PER_G)
    return np.clip(counts, adapt.ACC_COUNT_MIN, adapt.ACC_COUNT_MAX).astype("int64")


#: How many samples are printed at a time: the working memory of printing a
#: stream does not grow with its length.
_ROWS_PER_CHUNK: int = 1 << 18

_ZERO, _MINUS, _POINT, _COMMA, _NEWLINE = (ord(c) for c in "0-.,\n")


def _integer_text(values: np.ndarray, negative: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each magnitude's decimal digits, signed by ``negative``: ``(chars, used)``, ``(n, width)`` each.

    ``chars`` holds ASCII; ``used`` marks the characters the number is
    written with (its sign where negative, its digits from the most significant
    one, which is the last when the number is 0). Integer arithmetic only.
    """
    magnitude = np.abs(values.astype("int64"))
    width = len(str(int(magnitude.max()))) if magnitude.size else 1
    powers = 10 ** np.arange(width - 1, -1, -1, dtype="int64")
    chars = np.empty((magnitude.size, width + 1), dtype="uint8")
    used = np.empty(chars.shape, dtype=bool)
    chars[:, 0] = _MINUS
    used[:, 0] = negative
    chars[:, 1:] = (magnitude[:, None] // powers) % 10 + _ZERO
    used[:, 1:] = magnitude[:, None] >= powers
    used[:, -1] = True
    return chars, used


def _column(value: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """One fixed character on every row."""
    return np.full((n, 1), value, dtype="uint8"), np.ones((n, 1), dtype=bool)


def _text(blocks: list[tuple[np.ndarray, np.ndarray]]) -> bytes:
    """Rows of characters laid side by side, the unused ones dropped."""
    chars = np.concatenate([b[0] for b in blocks], axis=1)
    used = np.concatenate([b[1] for b in blocks], axis=1)
    return chars[used].tobytes()


def _acc_rows(counts: np.ndarray) -> bytes:
    """``x,y,z`` per row, integer counts."""
    out = []
    for first in range(0, len(counts), _ROWS_PER_CHUNK):
        chunk = counts[first:first + _ROWS_PER_CHUNK].astype("int64")
        n = len(chunk)
        blocks = []
        for axis in range(3):
            blocks.append(_integer_text(chunk[:, axis], chunk[:, axis] < 0))
            blocks.append(_column(_COMMA if axis < 2 else _NEWLINE, n))
        out.append(_text(blocks))
    return b"".join(out)


def _decimal_rows(numbers: np.ndarray, decimals: int) -> bytes:
    """One number per row, rounded half to even onto ``decimals`` places.

    Each number is first made an integer count of ``10**-decimals`` units, and
    its text built from that integer alone: the text Python's
    ``f"{value:.{decimals}f}"`` gives the rounded number.
    """
    out = []
    unit = 10**decimals
    powers = 10 ** np.arange(decimals - 1, -1, -1, dtype="int64")
    for first in range(0, len(numbers), _ROWS_PER_CHUNK):
        chunk = np.rint(numbers[first:first + _ROWS_PER_CHUNK] * float(unit)).astype("int64")
        n = len(chunk)
        magnitude = np.abs(chunk)
        # Every digit of the fraction is written, its leading zeros too.
        fraction = ((magnitude % unit)[:, None] // powers % 10 + _ZERO).astype("uint8")
        out.append(_text([
            _integer_text(magnitude // unit, chunk < 0),
            _column(_POINT, n),
            (fraction, np.ones(fraction.shape, dtype=bool)),
            _column(_NEWLINE, n),
        ]))
    return b"".join(out)


def _header(stream: str, t0_unix: int, width: int) -> bytes:
    """Rows 0 and 1: the start and the rate, repeated across ``width`` columns."""
    start = f"{t0_unix:.{START_DECIMALS[stream]}f}"
    rate = f"{RATES_HZ[stream]:.{RATE_DECIMALS}f}"
    joiner = ACC_HEADER_SEPARATOR if width > 1 else ""
    return (joiner.join([start] * width) + "\n" + joiner.join([rate] * width) + "\n").encode("ascii")


def stream_csv(stream: str, t0_unix: int, values: np.ndarray) -> bytes:
    """One stream's file, as the E4 writes it.

    Parameters
    ----------
    stream : str
        A key of :data:`RATES_HZ`.
    t0_unix : int
        The session start, whole UNIX seconds, UTC.
    values : numpy.ndarray
        ``ACC``: ``(n, 3)`` integer counts (:func:`acc_counts`). Otherwise
        ``(n,)`` finite floats in the stream's unit (BVP arbitrary units, EDA
        microsiemens, TEMP degrees Celsius), rounded half to even onto
        :data:`DECIMALS`. ``n`` may be 0: a file holding only its two rows.

    Returns
    -------
    bytes
        The file: ASCII, LF line ends, a final newline.

    Raises
    ------
    ValueError
        On an unknown stream, a wrong shape or dtype, a value that is not
        finite, or an ``ACC`` count outside the rails.
    """
    if stream not in RATES_HZ:
        raise ValueError(f"unknown E4 stream {stream!r}; known: {tuple(RATES_HZ)}")
    t0_unix = int(t0_unix)
    values = np.asarray(values)
    if stream == "ACC":
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError(f"ACC must be (n, 3) counts, got shape {values.shape}")
        if values.size and not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"ACC must hold integer counts of 1/64 g, got dtype {values.dtype}")
        if values.size and (values.min() < adapt.ACC_COUNT_MIN or values.max() > adapt.ACC_COUNT_MAX):
            raise ValueError(
                f"an ACC count lies outside the device's rails "
                f"[{adapt.ACC_COUNT_MIN}, {adapt.ACC_COUNT_MAX}]"
            )
        return _header(stream, t0_unix, 3) + _acc_rows(values)

    if values.ndim != 1:
        raise ValueError(f"{stream} must be (n,) values, got shape {values.shape}")
    numbers = np.asarray(values, dtype="float64")
    if not np.isfinite(numbers).all():
        raise ValueError(f"{stream} holds a value that is not finite")
    return _header(stream, t0_unix, 1) + _decimal_rows(numbers, DECIMALS[stream])


def stream_path(participant_id: str, session_id: str, stream: str) -> str:
    """Where one stream's file sits, posix and relative to the dataset root.

    ``sourcedata/<participant_id>/<session_id>/wearable/<stream>.csv``, the
    stream's name in lowercase as a release lays it out (the reader matches
    either case).

    Raises
    ------
    ValueError
        On an unknown stream, or an id the generic layout cannot hold: the
        participant folder starts ``sub-`` and the session folder ``ses-``,
        and both are identifiers (``schema.ID_PATTERN``).
    """
    if stream not in RATES_HZ:
        raise ValueError(f"unknown E4 stream {stream!r}; known: {tuple(RATES_HZ)}")
    for value, prefix in ((participant_id, layout.SUBJECT_PREFIX), (session_id, layout.SESSION_PREFIX)):
        if not (isinstance(value, str) and value.startswith(prefix) and schema.ID_PATTERN.match(value)):
            raise ValueError(
                f"{value!r} cannot name a folder of the generic layout: it must start "
                f"{prefix!r} and match {schema.ID_PATTERN.pattern}"
            )
    return "/".join(
        (layout.SOURCEDATA_DIR, participant_id, session_id, layout.MODALITY_DIR,
         stream.lower() + fetch.STREAM_SUFFIX)
    )


def session_files(
    participant_id: str,
    session_id: str,
    t0_unix: int,
    streams: t.Mapping[str, np.ndarray],
) -> list[tuple[str, bytes]]:
    """One recording's files: ``(path, bytes)`` per stream, in :data:`RATES_HZ`'s order.

    The streams start together, at ``t0_unix``, and end together: each holds
    the same duration at its own rate. (A real E4's streams end tens of
    seconds apart, its clock drift; a fixture that wants that writes the
    streams with :func:`stream_csv` itself.)

    Parameters
    ----------
    participant_id, session_id : str
        The recording's folders (:func:`stream_path`).
    t0_unix : int
        The session start, whole UNIX seconds, UTC.
    streams : mapping
        ``{stream: values}`` for one or more keys of :data:`RATES_HZ`, as
        :func:`stream_csv` takes them.

    Returns
    -------
    list of (str, bytes)
        Each path posix and relative to the dataset root (:func:`stream_path`).

    Raises
    ------
    ValueError
        On no stream, an unknown stream, streams of different durations, or
        anything :func:`stream_path` or :func:`stream_csv` refuses.
    """
    if not streams:
        raise ValueError("a session needs at least one stream")
    unknown = sorted(set(streams) - set(RATES_HZ))
    if unknown:
        raise ValueError(f"unknown E4 stream(s) {unknown}; known: {tuple(RATES_HZ)}")
    # Durations compared as exact fractions of samples over rates: every rate
    # is a whole number of hertz.
    durations = {name: len(np.asarray(values)) / RATES_HZ[name] for name, values in streams.items()}
    if len(set(durations.values())) > 1:
        raise ValueError(
            "the streams of one session start and end together; their durations, "
            f"in seconds, differ: {durations}"
        )
    return [
        (stream_path(participant_id, session_id, name), stream_csv(name, t0_unix, streams[name]))
        for name in RATES_HZ
        if name in streams
    ]


__all__ = [
    "ACC_HEADER_SEPARATOR",
    "DECIMALS",
    "RATES_HZ",
    "RATE_DECIMALS",
    "START_DECIMALS",
    "acc_counts",
    "session_files",
    "stream_csv",
    "stream_path",
]
