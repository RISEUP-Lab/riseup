"""Construction and shared QC for the canonical tables.

The canonical tables are **the contract** -- the
representation of the data, one truth per dataset, with nothing in them
depending on an analysis choice:

- ``epochs.py``    -- ``(participant_id, timestamp)``, regular fixed grid, one
  ``epoch_length_s`` per table.
- the ``intervals`` table -- ``(participant_id, night_date)``, one row per
  night with a detected sleep window. **Produced by ``sensors/accelerometer/sleep_episodes.py``,
  and there is deliberately no ``intervals.py`` here** -- see Status below.
- ``daily.py``     -- ``(participant_id, date)``, one calendar day.
- ``participants.py`` -- ``(participant_id, timestamp)``, one state change. The odd
  one out: this table is **supplied by the dataset owner**, not produced here,
  so the module finds, reads and *validates* a file rather than constructing
  one. Clinical status is input to RISE UP; ``labeling.py`` joins from it.

The criterion that decides where a feature lives: **its natural support**. A
physiological or calendar unit -- an epoch, a night, a day -- means canonical.
An analysis window the user chose means downstream, in ``windowing/``.

Column names and dtypes stay in ``schema.py``, which remains the single source
of truth; this subpackage owns *construction* and the QC shared between the
producers that write into these tables.

Status: ``daily.py``, ``epochs.py`` and ``participants.py`` are built.
``epochs.py`` owns the source-neutral half of epoch construction --
``aggregate_epochs()`` and ``wear_from_coverage()`` -- while the
raw-accelerometer half stays in ``sensors/accelerometer/epoching.py``.

**There is no ``intervals.py``, deliberately**. ``sensors/accelerometer/sleep_episodes.py``
produces the ``intervals`` table, and a vendor path reaches the same rules through
``attach_night_qc``, so a placeholder module here would advertise a gap that is
closed: a placeholder is absence dressed as data. The table itself is documented
with the canonical tables.
"""
