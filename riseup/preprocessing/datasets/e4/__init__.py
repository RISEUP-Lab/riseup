"""Empatica E4 adapter -- for any E4 root.

A **raw-sensor** dataset, so this adapter stops at the raw signal table and a
``sensors/`` pipeline takes it from there. That is the
opposite of the All of Us pathway, which has no raw signal and emits the canonical
tables directly -- which is why ``e4`` appears in ``DATASET_ADAPTERS`` and
``aou`` deliberately does not.

::

    fetch.py        locate + read each session's *.csv   -> one dict per session
    adapt.py        that -> the raw signal table          (PURE, no I/O)
    compliance.py   check_root: listings and the participants file only
    synthetic.py    arrays -> each stream's CSV bytes     (PURE, writes nothing)

``fetch`` reads two layouts, detected per root: the generic
``sourcedata/sub-XX/ses-YY/wearable/`` a release lays out, and the vendor's own
export, ``sourcedata/<export code>/``. Only where the files sit and
how a recording is named differ; ``adapt`` never knows which.

There is no ``materialize.py``: the source is directories of CSV already on
disk, not a BigQuery extract, so there is nothing costly to make cheaply
readable first.

``synthetic.py`` is the pathway's fixture generator: the **writer** of the
E4's CSV export, arrays in physical units to the bytes the device writes,
beside ``fetch``'s reader, so the format is known in one place. It is pure (it
returns bytes and writes nothing), and its tests read every stream it writes
back through ``fetch.read_stream``. The adapter's golden fixtures, built from
seeded in-test helpers, stay in ``tests/preprocessing/datasets/e4/``: the
adapter is developed against real recordings, and ``adapt()`` is tested with
no dataset root reachable.

**Scope: all four raw streams.** An E4 emits raw ACC/BVP/EDA/TEMP *and*
vendor-derived HR/IBI at once, and the adapter dispatches per stream rather than
per dataset. ``ACC.csv`` feeds the accelerometer pipeline; ``TEMP.csv`` is held
onto the ACC axis for that pipeline's calibration, plausibility bound and
``temp_avg``, and onto the EDA axis for Kleckner's rule 3; ``EDA.csv`` and
``BVP.csv`` reach ``sensors/eda/`` and ``sensors/bvp/`` on
their own axes at their own rates. ``HR.csv`` is read by nothing, being
vendor-derived from the BVP this adapter already carries, and ``IBI.csv`` is
out of scope.

Two facts about the device's export that shape everything below, both measured
rather than assumed:

- **E4 CSVs carry no time column at all.** Row 0 is the session start (UNIX,
  UTC), row 1 the sampling rate, rows 2+ the samples. So the axis is
  *reconstructed*, and ``adapt`` declares ``time_axis="reconstructed"`` --
  the one sanctioned exception to the dataset-root contract's recorded-axis
  rule, which was written against a device that *had* an axis to throw away.
- **``info.txt`` is byte-identical across every session**, so it carries no
  per-session information: no device id, no wear site, no timezone. Everything
  E4's ``meta.json`` equivalent would have supplied comes from the study's own
  ``participants.parquet`` instead, read in ``fetch``.
"""
