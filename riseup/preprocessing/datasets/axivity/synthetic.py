"""Synthetic Axivity fixtures -- fake input in the shape ``fetch.py`` returns.

The Axivity pathway's fixture generator, runnable locally regardless of data access. Its output is the
**exact shape ``fetch`` produces**, so ``adapt.py`` can be exercised end to end with no ``.cwa`` file, no
dataset root, and no device.

Matching ``fetch``'s output shape rather than some convenient intermediate is
the whole point. A fixture that entered further downstream would exercise a
code path the real data never takes, which is worse than having no fixture --
so what this module returns is what ``fetch.fetch_subject`` returns, and
nothing in ``adapt.py`` can tell the difference.

``.cwa`` is a compiled binary format, so this does not synthesize one. It
synthesizes what a *read* of one produces, which is the boundary that matters:
everything above the reader is covered, and the reader itself is covered
against real device files in ``tests/.../test_readers.py``.
"""

import numpy as np
import pandas as pd

from riseup.preprocessing.sensors.accelerometer.readers import CWA_TEMPERATURE_CONVERSION

#: An Axivity pathway ``meta.json`` (Axivity AX6, non-dominant wrist).
DEFAULT_SIDECAR: dict = {
    "accelRange": 8,
    "gyroRange": None,
    "gyroUsed": False,
    "Manufacturer": "Axivity Ltd",
    "ManufacturersModelName": "AX6",
    "TaskDescription": "Synthetic fixture -- not a real recording.",
    "RecordingTimezone": "Europe/London",
    "WearSite": "non_dominant_wrist",
    "WearSiteDetail": "Synthetic fixture",
    "TrackedPoint": "left_wrist",
}

#: An example study acronym, as a root declares it in ``dataset_description.json``.
#: Carried on every synthetic session so ``adapt.compose_source`` produces a
#: ``source`` of the same form a real root does (``"icl_AX6"``) -- a fixture
#: whose provenance differs from production's is a fixture exercising a path
#: the real data never takes.
DEFAULT_DATASET_ACRONYM: str = "icl"

DEFAULT_SAMPLE_RATE_HZ: float = 12.5

#: What a read of an AX6 at +/-8 g reports of how its accelerometer is stored
#: (``cwa_reader.read_cwa``'s ``AccelRange``, ``AccelUnit``, ``AccelPacking``),
#: from which the adapter works out the rails.
DEFAULT_ACCEL_STORAGE: dict = {"AccelRange": 8.0, "AccelUnit": 1.0 / 4096, "AccelPacking": "unpacked"}
DEFAULT_DEVICE_ID: int = 999999


def make_session(
    *,
    start: str = "2026-01-01 00:00:00",
    n_samples: int = 1000,
    sample_rate_hz: float = DEFAULT_SAMPLE_RATE_HZ,
    session_id: str | None = None,
    with_temperature: bool = True,
    jitter_s: float = 0.0,
    seed: int = 0,
    sidecar: dict | None = None,
    device_id: int = DEFAULT_DEVICE_ID,
    read_errors: int = 0,
    dataset_acronym: str | None = DEFAULT_DATASET_ACRONYM,
) -> dict:
    """Build one synthetic session in ``fetch.fetch_session``'s output shape.

    Parameters
    ----------
    start : str
        First sample's naive local timestamp.
    n_samples : int
        Number of samples.
    sample_rate_hz : float
        The *nominal* configured rate, reported as ``SampleRate``.
    session_id : str, optional
        e.g. ``"ses-001"``. ``None`` for a flat single-session subject.
    with_temperature : bool
        Include a ``temperature`` channel. Set False to imitate a device that
        records none -- a real case: ActiGraph ``.gt3x`` has no temperature.
    jitter_s : float
        Standard deviation of per-sample timing jitter. Non-zero reproduces
        the wandering inter-sample interval a real Axivity shows, which is why
        the time axis is recorded rather than reconstructed.
    seed : int
        Seed for reproducibility -- the same arguments always give the same
        fixture, which is what lets a golden test assert exact values.
    sidecar : dict, optional
        Overrides :data:`DEFAULT_SIDECAR`.
    device_id : int
        Reported as ``DeviceID``.
    read_errors : int
        Reported as ``ReadErrors``.
    dataset_acronym : str, optional
        The root's ``Acronym``, which ``fetch.fetch_subject`` attaches to every
        real session and which ``adapt.compose_source`` turns into the study
        half of ``source``. Defaults to :data:`DEFAULT_DATASET_ACRONYM` so a
        synthetic subject produces a conformant ``source`` end to end; pass
        ``None`` to imitate a root that declares none.

    Returns
    -------
    dict
        ``{"data": pd.DataFrame, "info": dict, "sidecar": dict,
        "session_id": str | None, "dataset_acronym": str | None}`` -- exactly
        what ``fetch.fetch_session`` returns, plus the root-level field
        ``fetch.fetch_subject`` adds.
    """
    rng = np.random.default_rng(seed)
    period_s = 1.0 / sample_rate_hz

    offsets = np.arange(n_samples, dtype="float64") * period_s
    if jitter_s:
        offsets = offsets + rng.normal(0.0, jitter_s, n_samples)
        offsets = np.maximum.accumulate(offsets)  # time must not run backwards
    index = pd.to_datetime(start) + pd.to_timedelta(offsets, unit="s")

    # A slow oscillation around 1 g on z, so the frame looks like a worn
    # device rather than noise -- enough for calibration and non-wear to have
    # something to act on, without pretending to be physiologically real.
    phase = np.linspace(0.0, 4.0 * np.pi, n_samples)
    columns = {
        "x": 0.02 * np.sin(phase) + rng.normal(0.0, 0.005, n_samples),
        "y": 0.02 * np.cos(phase) + rng.normal(0.0, 0.005, n_samples),
        "z": 1.0 + 0.02 * np.sin(phase / 2) + rng.normal(0.0, 0.005, n_samples),
    }
    if with_temperature:
        columns["temperature"] = 30.0 + 0.5 * np.sin(phase / 8)

    data = pd.DataFrame(columns, index=pd.DatetimeIndex(index))

    return {
        "data": data,
        "info": {
            "SampleRate": sample_rate_hz,
            "DeviceID": device_id,
            "ReadErrors": read_errors,
            # What the reader adds to every .cwa read (readers.read_raw_signal).
            "TemperatureConversion": CWA_TEMPERATURE_CONVERSION,
            "Filename": f"synthetic{'' if session_id is None else '_' + session_id}.cwa",
            **DEFAULT_ACCEL_STORAGE,
        },
        "sidecar": dict(DEFAULT_SIDECAR if sidecar is None else sidecar),
        "session_id": session_id,
        "dataset_acronym": dataset_acronym,
    }


def make_subject(
    *,
    n_sessions: int = 1,
    n_samples: int = 1000,
    start: str = "2026-01-01 00:00:00",
    gap_hours: float = 24.0,
    **session_kwargs,
) -> list[dict]:
    """Build a synthetic subject's sessions, in ``fetch.fetch_subject``'s shape.

    Parameters
    ----------
    n_sessions : int
        How many sessions. ``1`` gives the flat layout (``session_id=None``);
        more gives ``ses-001``, ``ses-002``,....
    n_samples : int
        Samples per session.
    start : str
        First session's start.
    gap_hours : float
        Gap between consecutive sessions. Real gaps show up as gaps in
        ``time`` rather than as session identity, so this is what exercises
        that behaviour.
    **session_kwargs
        Passed through to :func:`make_session`.

    Returns
    -------
    list of dict
    """
    if n_sessions < 1:
        raise ValueError(f"n_sessions must be >= 1, got {n_sessions}")

    # Taken once, outside the loop: popping inside it would mutate the kwargs
    # after the first iteration and silently reset the seed.
    base_seed = session_kwargs.pop("seed", 0)

    sessions = []
    for i in range(n_sessions):
        session_start = pd.to_datetime(start) + pd.Timedelta(hours=gap_hours * i)
        sessions.append(
            make_session(
                start=str(session_start),
                n_samples=n_samples,
                session_id=None if n_sessions == 1 else f"ses-{i + 1:03d}",
                # Vary per session so two sessions are not identical signals.
                seed=base_seed + i,
                **session_kwargs,
            )
        )
    return sessions
