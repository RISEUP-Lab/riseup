"""Raw-sensor pipelines -- one per sensor modality.

A **pipeline** is a signal-processing chain that turns raw sensor data into
canonical-table content. The organising unit is the
*stream*, not the dataset: one device can emit a raw accelerometer stream (a
pipeline runs) and a vendor-derived stream (no pipeline runs) at the same time.

There are three implemented pipelines: ``accelerometer/``, and
``eda/`` and ``bvp/``. ``ecg/`` is the one remaining declared placeholder.

There is no ``temp/``: ``epochs.temp_avg`` is produced already, by
``accelerometer/epoching.py``, from the ``temperature`` channel the raw signal
table carries.

The accelerometer is **privileged, not merely first**: it owns the epoch grid,
``wear_flag`` and ``sleep_stage``, and every other modality is epoched onto the
same calendar-aligned bins at its own native rate and left-joined onto the
epochs it produced. That is a statement about what this package computes --
non-wear, calibration and sleep are all accelerometer algorithms -- not about
what a device records.

There is deliberately **no vendor pipeline and no counts pipeline**. Vendor data
arrives already in canonical shape and needs normalisation utilities, not
extraction. Activity counts are a *metric* computed inside the accelerometer
pipeline where raw signal exists, and pre-epoched input where it does not.
"""
