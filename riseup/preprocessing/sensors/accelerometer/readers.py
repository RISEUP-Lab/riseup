"""Format-to-reader registry for raw accelerometer files.

One dict mapping a file extension to the callable that turns it into an
unprocessed signal frame, so supporting a new device is a **registry entry, not
a new module**.

This is the entry point of the raw-sensor route: ``fetch()`` calls it, the
resulting frame is shaped into the raw signal table by ``adapt()``, and the
``sensors/accelerometer/`` pipeline turns that into canonical-table content.
It reads a file and nothing else -- no calibration, no non-wear, no resampling
-- so what comes back is the signal as the device recorded it, in the device's
own naive local time; the pipeline's later stages are explicit, reported steps
rather than side effects of a read.

What is read, and by what
-------------------------
- **Axivity ``.cwa``** is read by ``cwa_reader.read_cwa``, this package's own
  reader of the format Open Movement publishes. That module's docstring gives
  the frame it returns and its rules: corrupt blocks dropped and counted
  (``info["ReadErrors"]``, in the quality record as ``raw_signal_qc.read_errors``),
  sample times truncated to whole milliseconds, and the temperature by
  Axivity's own conversion (:func:`axivity_temperature_c`;
  ``info["TemperatureConversion"]`` records it, and the quality record carries it as
  ``raw_signal_qc.temperature_conversion``).
- **ActiGraph ``.gt3x`` and GENEActiv ``.bin``** are known formats with no
  reader in this version: no reader under a permissive licence reads them
  correctly today. Reading one raises :class:`NotImplementedError` saying so.
- **Empatica Avro and APDM HDF5** are known and not wired here: EmbracePlus has
  its own pathway (``datasets/eplus/``), and no APDM file has been seen yet.

Channels differ by format, and that is load-bearing
---------------------------------------------------
Axivity ``.cwa`` carries a temperature channel; ActiGraph ``.gt3x`` does not.
Only the temperature-based non-wear backends (``"detach"``) need it -- the
default ``"accel_threshold"`` (van Hees SD+range) is device-agnostic -- but a
caller must be able to find out *before* choosing a method rather than
discovering it as a ``KeyError`` mid-pipeline. :func:`channels_for` reports it,
and every spec in :data:`READERS` declares it.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .cwa_reader import read_cwa

#: Channel names this package uses for a tri-axial accelerometer, plus the
#: optional on-device temperature channel.
ACCEL_CHANNELS: tuple[str, ...] = ("x", "y", "z")
TEMPERATURE_CHANNEL: str = "temperature"

#: What ``info["TemperatureConversion"]`` says of a ``.cwa`` read: the
#: specification's conversion of the block's raw reading (:func:`axivity_temperature_c`).
CWA_TEMPERATURE_CONVERSION: str = "raw * 75 / 256 - 50"


@dataclass(frozen=True)
class ReaderSpec:
    """One entry in the format registry.

    Attributes
    ----------
    name : str
        Human-readable format name, e.g. ``"Axivity CWA"``.
    backend : str or None
        What reads it, or would: ``"riseup"`` (this package's own reader),
        ``"skdh"``; ``None`` where nothing is named.
    channels : tuple of str
        Channels this format provides. ``"temperature"`` is present only for
        the devices that actually record it.
    implemented : bool
        False for formats that are *known and specified* but not wired up.
        Dispatching to one raises :class:`NotImplementedError` -- a declared
        gap, never a silent failure.
    note : str
        Why this backend, or what is still missing.
    """

    name: str
    backend: str | None
    channels: tuple[str, ...]
    implemented: bool
    note: str = ""


def axivity_temperature_c(raw) -> np.ndarray:
    """Axivity's conversion of a CWA block's 10-bit temperature reading to degC.

    ``raw * 75 / 256 - 50``, as Open Movement's ``cwa.h`` (the CWA file
    specification) and the AX3/AX6 datasheets give it. Exact in float32 for
    every 10-bit reading.
    """
    return (np.asarray(raw, dtype=np.float64) * 75.0 / 256.0 - 50.0).astype(np.float32)


def _read_cwa(path: Path) -> dict:
    """Read an Axivity ``.cwa`` file (``cwa_reader.read_cwa``; its docstring gives the frame)."""
    return read_cwa(path)


def _not_in_this_version(name: str):
    """Build a reader for a known format that this version of RISE UP does not read."""

    def _reader(path: Path) -> dict:
        raise NotImplementedError(
            f"{Path(path).name}: {name} is a known format, but no reader for it is wired in "
            "this version of RISE UP."
        )

    return _reader


def _unimplemented(backend_class: str):
    """Build a reader that fails loudly, naming what would implement it."""

    def _reader(path: Path) -> dict:
        raise NotImplementedError(
            f"{path.suffix} is a known format but its reader is not wired up yet. "
            f"Implement it with {backend_class} and register it in "
            f"riseup.preprocessing.sensors.accelerometer.readers.READERS."
        )

    return _reader


#: Extension -> (spec, reader callable). Extensions are lower-case and include
#: the leading dot.
READERS: dict[str, tuple[ReaderSpec, object]] = {
    ".cwa": (
        ReaderSpec(
            name="Axivity CWA",
            backend="riseup",
            channels=(*ACCEL_CHANNELS, TEMPERATURE_CHANNEL),
            implemented=True,
            note=(
                "riseup's own reader (cwa_reader.py): corrupt blocks dropped and counted, "
                "times truncated to whole milliseconds, temperature by Axivity's conversion."
            ),
        ),
        _read_cwa,
    ),
    ".gt3x": (
        ReaderSpec(
            name="ActiGraph GT3X",
            backend=None,
            channels=ACCEL_CHANNELS,
            implemented=False,
            note=(
                "No reader in this version: none under a permissive licence reads it correctly "
                "today. No temperature channel, so temperature-based non-wear backends cannot "
                "run on it; the default accel_threshold can."
            ),
        ),
        _not_in_this_version("ActiGraph GT3X"),
    ),
    ".bin": (
        ReaderSpec(
            name="GENEActiv BIN",
            backend=None,
            channels=(*ACCEL_CHANNELS, TEMPERATURE_CHANNEL),
            implemented=False,
            note=(
                "No reader in this version: skdh.io.ReadBin is installed but failed on a public "
                "GENEActiv file, and no other reader under a permissive licence was found."
            ),
        ),
        _not_in_this_version("GENEActiv BIN"),
    ),
    ".avro": (
        ReaderSpec(
            name="Empatica Embrace Plus Avro",
            backend="skdh",
            channels=ACCEL_CHANNELS,
            implemented=False,
            note=(
                "Not used: datasets/eplus/ reads Avro itself through fastavro, because "
                "skdh.io.ReadEmpaticaAvro resamples every stream onto the accelerometer "
                "grid, which the multi-rate raw table forbids."
            ),
        ),
        _unimplemented("skdh.io.ReadEmpaticaAvro"),
    ),
    ".h5": (
        ReaderSpec(
            name="APDM HDF5",
            backend="skdh",
            channels=ACCEL_CHANNELS,
            implemented=False,
            note="skdh.io.ReadApdmH5 is installed; no sample file to validate against yet.",
        ),
        _unimplemented("skdh.io.ReadApdmH5"),
    ),
}


def supported_formats() -> tuple[str, ...]:
    """Extensions this registry can actually read, sorted.

    Returns
    -------
    tuple of str
        Only formats whose reader is implemented. Known-but-unwired formats are
        deliberately excluded -- see :func:`known_formats`.
    """
    return tuple(sorted(ext for ext, (spec, _) in READERS.items() if spec.implemented))


def known_formats() -> tuple[str, ...]:
    """Every extension the registry knows about, implemented or not."""
    return tuple(sorted(READERS))


def reader_spec(file_format: str) -> ReaderSpec:
    """Look up one format's :class:`ReaderSpec`.

    Parameters
    ----------
    file_format : str
        Extension including the leading dot, e.g. ``".cwa"``. Case-insensitive.

    Returns
    -------
    ReaderSpec

    Raises
    ------
    ValueError
        If the format is not in the registry.
    """
    key = file_format.lower()
    if key not in READERS:
        raise ValueError(
            f"unknown accelerometer format {file_format!r}; known formats are "
            f"{known_formats()}"
        )
    return READERS[key][0]


def channels_for(file_format: str) -> tuple[str, ...]:
    """Channels a format provides.

    Lets a caller discover *before* running the pipeline that, say, ``.gt3x``
    has no temperature channel and so cannot use a temperature-based non-wear
    backend -- rather than hitting a ``KeyError`` several stages in.

    Parameters
    ----------
    file_format : str
        Extension including the leading dot, e.g. ``".gt3x"``.

    Returns
    -------
    tuple of str
    """
    return reader_spec(file_format).channels


def read_raw_signal(path, *, file_format: str | None = None) -> dict:
    """Read a raw accelerometer file into an unprocessed signal frame.

    Dispatches on the file's extension. This is a **read and nothing else** --
    no calibration, no non-wear detection, no resampling; every one of those is
    an explicit, reported pipeline stage downstream.

    Parameters
    ----------
    path : str or Path
        Path to the raw device file.
    file_format : str, optional
        Override the extension-based dispatch, e.g. to read a ``.cwa`` saved
        under a different suffix. Case-insensitive, leading dot included.

    Returns
    -------
    dict
        ``{"data": pd.DataFrame, "info": dict, "format": str}``. ``data`` is
        indexed by naive local timestamp with the channels
        :func:`channels_for` declares for this format; ``info`` is the
        reader's own read summary; ``format`` is the resolved extension.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist -- checked here so the error names the file
        rather than surfacing from inside a compiled reader.
    ValueError
        If the format is not in the registry.
    NotImplementedError
        If the format is known but no reader for it is wired up.
    """
    path = Path(path)
    key = (file_format or path.suffix).lower()
    if key not in READERS:
        raise ValueError(
            f"{path.name}: unknown accelerometer format {key!r}; known formats are "
            f"{known_formats()} (implemented: {supported_formats()})"
        )
    if not path.exists():
        raise FileNotFoundError(f"no such raw accelerometer file: {path}")

    _spec, reader = READERS[key]
    result = _read_and_check(reader, path, key)
    result["format"] = key
    return result


def _read_and_check(reader, path: Path, key: str) -> dict:
    """Run a reader and check the frame it returned is minimally usable."""
    result = reader(path)
    data = result["data"]

    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError(
            f"{path.name}: reader returned a {type(data.index).__name__} index; "
            "the raw-signal frame must be indexed by timestamp"
        )
    missing = [c for c in ACCEL_CHANNELS if c not in data.columns]
    if missing:
        raise ValueError(
            f"{path.name}: reader returned no {missing} column(s); got "
            f"{list(data.columns)}"
        )
    return result
