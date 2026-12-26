"""The raw signal table contract -- column names shared by adapters and pipelines.

The raw signal table is **not** a canonical table. It is
the handoff format between a raw-sensor adapter's ``adapt()`` and whichever
``sensors/`` pipeline consumes it: one row per *sample*, in the device's own
units, at the device's own rate. A week of 100 Hz accelerometry is tens of
millions of raw rows against about ten thousand minute epochs -- these are different
tiers of thing and ``schema.py``, which owns the canonical tables and their
gates, deliberately says nothing about this one.

It needs a home nonetheless, because the column names are a genuine contract
with two ends. ``datasets/axivity/adapt.py`` writes them and
``sensors_extraction.py`` reads them; before this module existed the names were
string literals at both ends, one rename away from a silent mismatch.

Deliberately dependency-free
----------------------------
Nothing is imported here, and nothing should be. Every raw-sensor ``adapt()``
must stay importable and unit-testable on a laptop with no data access and no
optional extras, which is enforced by an AST import
check in each adapter's tests. A module those adapters import has to be at least
as pure as they are -- the same reason ``provenance.py`` imports nothing.

There is no gate here on purpose
--------------------------------
The canonical tables get conformance gates because they are what this package
*hands over*. The raw signal table never leaves the process: it is built by an
adapter and consumed by a pipeline in the same call. A gate would be a runtime
cost on tens of millions of rows to catch a class of error the adapters' golden
fixtures already catch on five.
"""

#: The time axis, always the raw signal table's first column, ``datetime64[ns]``
#: and naive local. Whether it was *recorded* by the device or *reconstructed*
#: from a start time and a rate is a per-adapter fact reported as
#: ``metadata["time_axis"]``, not something a column name can express.
TIME_COLUMN: str = "time"

#: The session marker, always second. One session is one *deployment*: the
#: device went on, stayed on, and came off.
#:
#: This column is what lets a subject's sessions be **ordered together but
#: processed apart**. ``adapt_subject`` concatenates every session of one person
#: in chronological order, so the table reads as a single time-ordered series;
#: ``extract_epochs`` then groups on this column and runs calibration, non-wear
#: detection, epoching and sleep detection once per group. Ordering is
#: presentational, grouping is scientific, and conflating them is wrong in a way
#: that does not announce itself: van Hees autocalibration fits one offset/scale
#: sphere, so pooling deployments weeks apart -- possibly on a different
#: device -- splits the difference between two devices and
#: reports success.
#:
#: A dataset with no session concept (the Axivity pathway's flat ``sourcedata/sub-XX/wearable/``
#: layout) writes ``pd.NA`` here. ``groupby(dropna=False)`` reads that as the
#: single group it is, so the no-session case needs no special path.
#:
#: The marker does **not** stop at the pipeline:
#: ``extract_epochs`` carries it onto every canonical row as ``session_id``,
#: and ``schema.SESSION_COLUMN`` re-exports this constant so the name has one
#: definition at both ends. That is what lets a block of canonical rows be
#: traced back to the ``participants`` row describing the deployment.
#:
#: What has not changed is the *shape* of the output: a subject recorded across
#: several sessions still contributes to one ``epochs``, one ``intervals`` and
#: one ``daily``, inter-session gaps still appear as gaps in ``timestamp``, and
#: ``session_id`` is descriptive provenance that is deliberately kept OUT of
#: every uniqueness key -- see ``schema.SESSION_COLUMN`` for why.
SESSION_COLUMN: str = "session_id"

#: The tri-axial acceleration channels, in order, in *g*. Required -- a
#: raw-accelerometer table without all three cannot be calibrated (the sphere
#: criterion needs three axes) and cannot run HDCZA (the z-angle needs them
#: too).
ACCEL_COLUMNS: tuple[str, ...] = ("x", "y", "z")

#: Near-body temperature, in degrees Celsius. **Optional**: Axivity ``.cwa`` and
#: GENEActiv ``.bin`` record it, ActiGraph ``.gt3x`` does not, and the E4 records
#: it on its own 4 Hz clock rather than the accelerometer's. Absent means the
#: column is not there at all -- never a column of NaN, which would read as
#: "measured, and unmeasurable".
TEMPERATURE_COLUMN: str = "temperature"

# ---------------------------------------------------------------------------
# The multi-rate contract
# ---------------------------------------------------------------------------
#
# Until now the raw signal table was one frame: the accelerometer's, with
# temperature held onto its axis. That works while every consumed channel is
# slow enough to hold. It stops working at 64 Hz BVP, which cannot be placed on
# a 32 Hz grid at all -- a hold would discard every other beat-defining sample
# and an interpolation would manufacture ones the device never took. E4's EDA
# forces the same conclusion for a different reason: a nearest-sample hold from
# 4 Hz to 32 Hz produces a *staircase*, and the phasic decomposition is a
# high-pass filter, so every step edge becomes a response the skin never made.
#
# So ``adapt_subject`` may now return **either**:
#
#   - a single ``DataFrame`` -- the accelerometer frame, exactly as before. This
#     is not a legacy path: it is the right answer for every dataset whose
#     streams all share one clock (an Axivity ``.cwa``, and any single-sensor
#     device), and ``sensors_extraction`` normalises it to the mapping below.
#   - a ``dict[str, DataFrame]`` keyed by the modality constants here.
#
# Every frame carries :data:`TIME_COLUMN` and :data:`SESSION_COLUMN` plus its own
# channels, **on its own axis at its own rate**. Nothing may assume two frames
# share a length, a rate, or an endpoint: within one E4 session the streams end
# tens of seconds apart, because each stream stops when its own buffer does.
#
# The accelerometer frame is privileged and mandatory. It owns the epoch grid,
# ``wear_flag`` and ``sleep_stage``, and every other modality is left-joined onto
# the epochs it produces. That is a statement about what this package computes,
# not about what a device records: non-wear, calibration and sleep are all
# accelerometer algorithms, and a cohort with no accelerometer has no epoch grid
# for the other channels to land on.

#: The accelerometer modality -- ``x``/``y``/``z``, optionally ``temperature``.
#: Mandatory: it owns the epoch grid every other modality joins onto.
MODALITY_ACCELEROMETER: str = "accelerometer"

#: The electrodermal-activity modality. Its frame carries :data:`EDA_COLUMN`
#: and, where the device records one, :data:`TEMPERATURE_COLUMN` **on the EDA
#: axis** -- Kleckner 2018's rule 3 judges EDA validity by temperature, so the
#: two must be sample-aligned, and aligning them is the adapter's job because
#: only the adapter knows both native rates.
MODALITY_EDA: str = "eda"

#: The blood-volume-pulse (PPG) modality. Its frame carries :data:`BVP_COLUMN`.
MODALITY_BVP: str = "bvp"

#: Electrodermal activity, in microsiemens. The E4 reports the unit in its own
#: ``info.txt``; it is not a convention this package chose.
EDA_COLUMN: str = "eda"

#: Blood volume pulse, in the device's own arbitrary units. **Deliberately
#: unscaled and dimensionless.** An E4 documents no physical unit for BVP, and
#: inventing one would be absence dressed as data. Nothing downstream needs a scale: beat detection is
#: shape-based and the quality index is a correlation, so both are invariant to
#: it. Any future channel that *does* depend on amplitude (perfusion index, say)
#: must state the problem rather than assume a unit.
BVP_COLUMN: str = "bvp"

# ---------------------------------------------------------------------------
# A session without a sensor's samples
# ---------------------------------------------------------------------------
#
# A session may hold no sample of a sensor the run asked for while the
# participant's other sessions do, or none of them does. The participant is
# built from what there is: the pipeline gives that session no frame of the
# sensor, and its channels stay empty. Only the adapter knows why there is no
# sample -- the session's file is missing, the file or stream held no sample, or
# every block was too short to keep -- so it says so in the metadata it hands the
# pipeline, under the key below, in the words below, and the pipeline writes the
# reason into the session's quality record. A session the adapter says nothing
# about held no sample (NO_SAMPLES).

#: Metadata key: why a session holds no sample of a sensor the run asked for, as
#: ``{session_id: {modality: reason}}``, each reason one of :data:`NO_FILE`,
#: :data:`NO_SAMPLES` and :data:`NO_LONG_BLOCK`. Only sessions without a
#: sensor's samples are named; an adapter whose streams cannot be missing gives
#: none.
NO_SAMPLE_REASONS_KEY: str = "no_sample_reasons"

#: The session has no file of the sensor's stream (an E4 session without
#: ``EDA.csv``).
NO_FILE: str = "no file"

#: The session's file or stream holds no sample (an E4 file with its header
#: alone, or of no bytes; an EmbracePlus stream with no sample in any file).
NO_SAMPLES: str = "no samples"

#: The session's stream holds samples, but in no block long enough to keep (an
#: EmbracePlus stream whose every block is shorter than ``min_block_s``).
NO_LONG_BLOCK: str = "no block long enough"

#: Every reason, in the order above.
NO_SAMPLE_REASONS: tuple[str, ...] = (NO_FILE, NO_SAMPLES, NO_LONG_BLOCK)

# ---------------------------------------------------------------------------
# The accelerometer's rails
# ---------------------------------------------------------------------------
#
# A device reports acceleration as whole counts between a lowest and a highest
# count, and a sample beyond its range is reported at one of those two: it is
# *saturated*. The two values, in g, are the device's **rails**, and they are
# rarely symmetric: an 8-bit two's-complement reading at 64 counts per g (the
# Empatica E4) runs from -128 to +127 counts, -2.000 to +1.984 g, so its positive
# rail is one count short of its nominal +/-2 g range. A rail is a fact about the
# device and its file format, so each adapter declares its own, in the metadata
# it hands the pipeline, under the two keys below; ``qc.flag_at_rails`` is the one
# test that reads them.

#: Metadata key for the accelerometer's rails, ``[lowest, highest]`` in g, as
#: :func:`accel_rails` builds it. ``None`` when the adapter cannot establish them
#: (the sessions disagree, or the file does not say), and the saturation check
#: then reports "not run".
ACCEL_RAILS_KEY: str = "accel_rails_g"

#: Metadata key for the accelerometer's step at its rails, in g: one count. A
#: sample within half a step of a rail sits at it.
ACCEL_LSB_KEY: str = "accel_lsb_g"


def accel_rails(count_min: int, count_max: int, g_per_count: float) -> dict:
    """An accelerometer's rails, from the counts it reports and their size in g.

    The rule every adapter declares its rails by: the device reports whole counts
    from ``count_min`` to ``count_max``, each ``g_per_count`` g, so its rails are
    those two counts in g and its step at them is one count. An adapter supplies
    the counts from what it knows of the device (a bit depth, a range setting, the
    format's own fields); this function only turns them into the metadata the
    pipeline reads.

    Parameters
    ----------
    count_min, count_max : int
        The lowest and highest count the device reports on an axis, e.g. ``-128``
        and ``127`` for an 8-bit two's-complement reading.
    g_per_count : float
        The size of one count in g, e.g. ``1 / 64``.

    Returns
    -------
    dict
        ``{ACCEL_RAILS_KEY: [count_min * g_per_count, count_max * g_per_count],
        ACCEL_LSB_KEY: g_per_count}``.

    Raises
    ------
    ValueError
        If the counts do not straddle zero or the step is not positive: such a
        declaration describes no accelerometer.

    Examples
    --------
    >>> accel_rails(-128, 127, 1 / 64)
    {'accel_rails_g': [-2.0, 1.984375], 'accel_lsb_g': 0.015625}
    """
    if not count_min < 0 < count_max:
        raise ValueError(f"an accelerometer's counts straddle zero; got {count_min} to {count_max}")
    if not g_per_count > 0:
        raise ValueError(f"one count must be a positive size in g; got {g_per_count}")
    step = float(g_per_count)
    return {ACCEL_RAILS_KEY: [int(count_min) * step, int(count_max) * step], ACCEL_LSB_KEY: step}


def time_ordered(frame):
    """A raw signal frame in time order: the one rule every adapter orders its sessions by.

    The result is ``frame.sort_values(TIME_COLUMN, kind="stable")`` with a fresh
    ``0..n-1`` index. A stable sort keeps rows that share a time in the order the
    sessions were concatenated, and a ``NaT`` goes last.

    The sort copies every column, and a raw frame is tens of millions of rows.
    Sessions concatenated in chronological order are usually in time order
    already, and the sort would not move a row. So when the time column is
    already non-decreasing and the index is already ``0..n-1``, ``frame`` comes
    back as it is. Sessions that interleave or arrive out of order, and a ``NaT``,
    still go through the sort. Either way the rows, values, dtypes and index are
    the same.

    Written with the frame's own methods, so that this module still imports
    nothing.

    Parameters
    ----------
    frame : pandas.DataFrame
        A raw signal frame with a :data:`TIME_COLUMN`, as ``pandas.concat(...,
        ignore_index=True)`` leaves one.

    Returns
    -------
    pandas.DataFrame
        ``frame`` itself when it is already in order, else a sorted copy.
    """
    index = frame.index
    # Only a RangeIndex has `start` and `step`: 0, 1 and no name is the index
    # the sort's `ignore_index=True` would give.
    default_index = (
        getattr(index, "start", None) == 0 and getattr(index, "step", None) == 1 and index.name is None
    )
    # `is_monotonic_increasing` allows equal neighbours and is False when a NaT is present.
    if default_index and frame[TIME_COLUMN].is_monotonic_increasing:
        return frame
    return frame.sort_values(TIME_COLUMN, kind="stable", ignore_index=True)
