"""Empatica EmbracePlus adapter -- for any EmbracePlus root.

A **raw-sensor** dataset from the same vendor as ``datasets/e4/``, shipped as
Avro rather than CSV. All three verbs exist::

    materialize/   sourcedata/**/*.avro -> cache/segments.parquet,
                   cache/deployments.parquet, cache/reconciliation.json,
                   cache/_MANIFEST                       (once per project)
    fetch.py       the index -> one dict per MATCHED deployment, its files
                   decoded (every run, seconds per deployment)
    adapt.py       that -> the multi-rate raw signal table   (PURE, no I/O)

``fetch``/``adapt`` are the E4 pair's shape, so ``extract_epochs(dataset=
"eplus")`` drives them with no special case, and the three ``sensors/``
pipelines take over exactly as they do for the E4. What differs is recorded on
``adapt.py``: the axis is piecewise (one origin and one corrected rate per
~30-minute block, rebuilt in UTC from each file's own offset), a deployment
whose offset decreases between files is refused and named, blocks under a
required ``min_block_s`` are dropped and counted, and the canonical
``session_id`` is the deployment id the index cut rather than the study's
visit code -- ``cache/deployments.parquet`` is the bridge between the two.

Why a ``materialize()`` where E4 has none
------------------------------------------
The root is **date-major**: ``participant_data/<date>/<code>-<serial>/`` holds
every recording made that day, one ~30-minute Avro file per stream block, so a
participant's deployment is scattered across many folders and nothing on disk
names a deployment at all. Grouping by participant is free from filenames
(one listing, well under a second), but *what a file contains* -- each
stream's own start, corrected sampling rate and sample count, the UTC offset
in force, the firmware -- costs a decode, and one full pass over a study's
Avro takes minutes. So the index is built once and everything downstream
reads it. It is the *index* that earns the verb; the bytes themselves are not
copied, because ``start + rate + n`` is already the compact representation and
densifying it into one timestamped row per sample was measured at several
times the source.

Three properties of the format and of a visit-keyed study file shape the
design:

- **Each stream in each file has its own ``timestampStart`` and its own
  corrected ``samplingFrequency``.** The filename's unix timestamp tracks the
  accelerometer only; the five regular streams start up to ~5 s apart within one
  file. The time axis is therefore *piecewise* uniform -- re-anchored every
  block -- which is what makes a reconstructed axis safe here where a single
  start and rate drift by minutes over days on an Axivity.
- **A study's ``session_id`` may be a visit code, not a deployment.** One code
  can cover several separate wear periods months apart, and a code can be
  reused for a second person. So the **session is a deployment cut from the
  data's own contiguity** and the study file is joined *onto* it, not the
  reverse. That decision lives in :mod:`.materialize._deployments` and
  :mod:`.materialize._reconcile`.
- **A root may hold recordings the study file does not account for.**
  Reconciliation is therefore a first-class output of the index, reported
  in both directions and never netted, and an unmatched deployment is indexed
  but never given a synthetic ``participant_id``.

``fastavro`` is the one cohort-specific dependency (``riseup[eplus]``) and is
imported lazily inside the function that decodes a file, so importing this
package costs nothing without it.
"""
