# `python -m riseup.run.eplus`

Process a study's Empatica EmbracePlus recordings into the
[canonical tables](../../user-guide/tables/canonical-tables.md): the second of the two commands for
this device. The first, [`python -m riseup.run.eplus_materialize`](eplus_materialize.md), has
already worked out which files make up each *session* (one deployment of a band on a participant)
and matched each session to a *visit* (a row of the participants file: an occasion on which a
participant was given a band; the study's own word, kept for its rows), and kept that in the *segment index* under `cache/`. This command
reads the index, opens the files of each matched session, turns the raw signals into one row per
minute (an *epoch*), detects sleep and non-wear, and writes the four canonical tables (`epochs`,
`coverage`, `intervals` and `daily`) under the
[dataset folder](../../user-guide/tables/dataset-folder.md)'s `wearables/` directory, with a fifth,
[`sessions`](../../user-guide/tables/canonical-tables.md#the-sessions-table), that says which visit
each session came from. It stops there: windowed features are a separate step, available here behind
`--with-features`. What the device records and why there are two commands is on the
[Empatica EmbracePlus](../../user-guide/devices/eplus.md) page.

```bash
python -m riseup.run.eplus --data-root <folder> --min-block-s <seconds> [options]
```

The command needs two extras:

```bash
pip install "riseup[eplus,e4]"
```

The `eplus` extra installs fastavro, the library that reads Avro files, and the `e4` extra installs
NeuroKit2, which the [skin conductance](../../user-guide/sensors/skin-conductance.md) and
[pulse](../../user-guide/sensors/pulse.md) pipelines use. Without NeuroKit2 the command refuses at
once, with exit code 2, unless it is given `--sensors accelerometer`. Without fastavro it refuses
at once too, with exit code 2, before it reads or deletes anything; `--reconcile-only` and
`--backfill-sessions`, which open no file, run without it.

## An example

```bash
python -m riseup.run.eplus --data-root <folder> --min-block-s 60
```

`--min-block-s` has no default, and 60 is an example: every block of signal shorter than 60
seconds is dropped (see [Which sessions are processed](#which-sessions-are-processed)).
`<folder>` is the dataset folder the first command indexed:

```text
<folder>/
├── dataset_description.json      declares Acronym and TabularFileFormat
├── participants.tsv              one row per visit: participant_id, session_id, device_sn, timestamp
├── sourcedata/                   Empatica's export, with the Avro files
└── cache/                        the segment index, written by eplus_materialize
```

The demo datasets hold no EmbracePlus recordings, so no example here can run this command to its
end; the example on the [`python -m riseup.run.e4` page](e4.md) shows a build from start to
finish, and this command prints the same kind of lines. What can be shown is what the command
checks first. The demo dataset of the `sessions` kind holds invented E4 recordings:

```bash
python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
```

Called on it, the command checks the folder against the EmbracePlus layout, reports each
requirement as met or not, and refuses. The call below is the command's Python form (see
[From Python](#from-python)), which raises an error when the command refuses;
`sensors=["accelerometer"]` asks for movement only, so that the call does not need NeuroKit2:

```python
>>> from riseup.run import CommandError, eplus
>>> try:
...     eplus.build("riseup-demo-sessions", min_block_s=60, sensors=["accelerometer"])
... except CommandError as error:
...     print("exit code:", error.exit_code)
Checking riseup-demo-sessions against the Empatica EmbracePlus adapter: FAILS (2 problem(s))
  [ok  ] dataset_description.json: declares Acronym "demo_sessions", TabularFileFormat "parquet" and DeploymentRegime "episodic".
  [FAIL] recordings: no Avro file on Empatica's export layout: expected sourcedata/<site>/<study>/participant_data/<date>/<code>-<serial>/raw_data/v*/.
  [ok  ] participants file: 4 row(s), conformant.
  [FAIL] participants columns: this adapter needs participant_id, session_id, device_sn, timestamp; missing:
           - device_sn
           - timestamp
  [WARN] segment index: absent: not built. Build it with python -m riseup.run.eplus_materialize --data-root <folder> --gap-hours <hours> --join-tolerance-days <days> before processing.
exit code: 1
```

The E4 demo has a valid description and a participants file, but no Avro files, and its
participants file lacks two of the four columns, so the command stops with exit code 1 before it
reads any signal, and writes nothing. The last line of the check warns that there is no index. On
a folder that passes the rest, the command would stop for that reason, since it cannot run without
one. The warning names the command that builds the index, with its two settings left for you to
fill in.

On a folder that passes, the command goes on. It says whether the index is current, then counts the
sessions in the index: how many are in each of four states, with their size and hours, how many
matched ones are shorter than `--min-session-hours`, and how many sessions of how many participants
are left to process. Then, for each participant, it prints the epochs, days and nights that came
out, as the E4 command does, and how many of the participant's sessions were read (a session set
aside while it was processed, as described below, is counted among them). It ends with
the path of every table it wrote. With the default options it also prints the E4 command's note
that `mad` is not carried to the hourly table.

## What the folder must hold

The command needs three things in the folder:

- the recordings and the participants file that the first command needs: the Avro files on
  Empatica's layout under `sourcedata/`, and a participants file with one row per visit and the
  columns `participant_id`, `session_id`, `device_sn` and `timestamp` (see
  [`python -m riseup.run.eplus_materialize`](eplus_materialize.md#what-the-folder-must-hold));
- the segment index under `cache/`, built by the first command and current;
- `dataset_description.json`, which declares `TabularFileFormat`, the format the tables are
  written in (`parquet`, `tsv` or `csv`), and the study's `Acronym`, which goes into the `source`
  written on every row (not needed when `--source` is given); a `DeploymentRegime`, if declared,
  must be `episodic` or `continuous`.

It checks the first and the last before it reads anything, and stops with exit code 1 if the
check fails. The check also warns, without stopping, when two bands recorded under a code the
participants file lists have serial numbers that end in the same three characters
([below](#which-sessions-are-processed)). A field of the description that is missing or wrong is
named with what to write
([The dataset folder](../../user-guide/tables/dataset-folder.md#when-a-field-is-missing-or-wrong)).
It then looks for the index. With no index, it stops with exit code 1 and names the first command.
With a *stale* index, one built before the number of recordings changed or before the
participants file was last changed, or by a version of RISE UP that lays the index out
differently, it stops with exit code 1: build the index again with the
first command's `--overwrite`, or pass `--allow-stale-index` to process what the old index
describes. And when the folder already holds tables made from an earlier index (the index was
built again since), it stops with exit code 1 too: build the tables again with `--overwrite`.

The command does not work out the sessions itself: which sessions exist, and whose they are, is
read from the index. No time zone is needed, in the participants file or anywhere else, because
each Avro file states its own offset from UTC.

## Which sessions are processed

Only the sessions the index marks `matched`, those given to a participant by a visit in the
participants file, can be processed. Before reading any signal, the command leaves out every
matched session shorter than `--min-session-hours` (6 hours by default, the shortest day the
sleep detector analyses), measured in the index from the session's first sample to its last. It
prints the count of sessions in each state and writes it to
`wearables/qc/eplus_deployment_reconciliation.json`. `--reconcile-only` runs this step alone and
stops, which is a quick way to check a new index. Into a folder that holds no tables yet, it writes
the file. Once a build has written tables, the file is that build's: its count at the build's
`--min-session-hours`, and the participants it refused. The build writes it at the end of each run
that gets there: a run that is stopped or runs out of memory writes none, and a later run of the
same build replaces an earlier run's file. For a finished build, `--reconcile-only` prints the
count and leaves the file as it is; to count at other settings, build the tables again with them
and `--overwrite`. For a build that has not finished, or a finished one that left no file, it
writes the file as the build would now, from its
[build record](../../user-guide/tables/canonical-tables.md#the-build-record): at the build's own
`--min-session-hours` and `--min-block-s`, with the participants the build has refused so far.
While another run is writing the folder, it writes nothing and exits with 4.

With `--participants`, every participant named must have a usable session. One who has none, or
is not in the participants file, stops the run before any signal is read, with exit code 1; the
command names each such participant with the reason: every session matched to them is shorter
than `--min-session-hours`, no session in the index is matched to them, or they are not in the
participants file.

A participant listed under a code whose two bands' serial numbers end in the same three
characters is refused at this point, before any of their signal is read, and the others are
processed. The index tells the bands of one code apart by those characters only, so it cannot say
whose each band's sessions are. The refusal names the code and the bands; to build the
participants listed under it, remove that code's rows from the participants file (its recordings
are then left out), or keep one band's folders under the code and process the other band's in a
dataset folder of its own, then build the index and the tables again, both with `--overwrite`. A
dry run names the participants it would refuse.

A participant two of whose sessions overlap in time, by any amount, is refused at this point too,
before any of their signal is read, and the others are processed: a person has one recording at a
time, and RISE UP will not choose between two. The refusal names the two sessions with their first
and last times, in UTC; to build the participant, keep one of the two visits in the participants
file, then build the index and the tables again, both with `--overwrite`. A dry run names the
participants it would refuse, with the sessions.

One thing stops the whole run at this point, with exit code 1, because RISE UP will not choose for
you: if the participants file has two visits of one participant under the same *code* (the
identifier Empatica's export files a participant's data by, held in the file's `session_id`
column) on the same day, a session matched to that day cannot be traced to one of them, and the
run is refused: keep one row per participant, code and day.

While a session is read, four more rules apply. What was done to each session is kept in the
participant's [*quality record*](../../user-guide/tables/canonical-tables.md#the-quality-records)
(`wearables/qc/<participant>_qc_summary.json`, a file of checks on that participant's recordings).

- **Short blocks are dropped.** Each file gives each signal as a block: a start, a sampling rate
  and the samples. A block shorter than `--min-block-s` (its number of samples divided by its
  rate), too short for its stated rate to be trusted, is dropped, as is a block that states no
  usable rate, and the quality record counts them for each signal (`NBlocksDropped`). The option
  has no default, because it decides which samples exist. The index gives the length of every
  block (in `cache/segments.parquet`, `n_samples` divided by `sampling_frequency_hz`), which
  shows what a value would drop.
- **A session can be refused.** There are three reasons: the offset from UTC goes back between
  two of its files (the clocks changing in autumn, or a flight west), which would repeat an hour
  of local time; no accelerometer block is left; or a signal's rate is not within 2 % of one of
  the device's settings (32 or 64 Hz for acceleration, 64 Hz for the pulse wave, 1, 2, 3 or 4 Hz
  for skin conductance and for temperature). The participant's other sessions are still
  processed.
- **A signal can be missing.** A session with no skin conductance or pulse block left is processed
  without it, with a warning that says why (no block held a sample at a usable rate, or those at a
  usable rate were all shorter than `--min-block-s`), and those columns are empty for the session.
  A participant none of whose sessions has a block of a signal `--sensors` asks for is processed
  without that signal, with a warning naming them, and its columns are empty on every row of
  theirs. A session with no temperature block is
  processed without temperature, with a warning: its `temp_avg` is empty, and the participant's
  other sessions keep theirs. With `--wear-method detach` it is set aside instead, and named in
  the participant's quality record (the
  [temperature page](../../user-guide/sensors/temperature.md#what-it-writes) says more).
- **A session too short for the non-wear method is set aside.** Each method judges wear over a
  window, 60 minutes under the default `--wear-method accel_threshold` and 5 minutes under
  `--wear-method detach`, and a session shorter than its window cannot be judged, so it is left
  out, with a warning, and named in the quality record; the participant's other sessions are
  processed. Under either method, a session too short to fill one epoch (one
  row of `epochs`, `--epoch-length-s`, a minute by default) is set aside in the same way, before any session is processed: no row could be
  made from it. At the default `--min-session-hours` no session is that short.

Where the blocks of two consecutive files overlap in time, aligning the accelerometer to a
uniform sampling grid (`--resample-hz`) resolves it; where two samples fall on exactly the same
instant, the earlier file's is kept, and the quality record counts the others for each signal
(`NSamplesCollided`).

A participant whose every session is refused or set aside, who is refused for their code's bands,
or two of whose sessions overlap, is refused, named in the output and in the reconciliation file,
and the tables are still completed for everyone else, with exit code 0. A refused participant has
no row in the tables and no quality record. The build record keeps every participant the build
refused (`participants_refused`), in every run of a build that was stopped and resumed, and the
reconciliation file holds the same list once the build has finished.

A participant built without skin conductance or pulse, in some or all of their sessions, is not
refused. The summary printed at the end of the build lists them, for each sensor, in two groups:
those without it in every session and those without it in some, each with how many and who. The
build record keeps the same lists (`participants_without_sensors`) in every run of a build that
was stopped and resumed, and each participant's quality record names, for each sensor, the
sessions without it and why (`no samples` or `no block long enough`).

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `wearables/epochs/epoch_60s.parquet` | one row per participant per minute |
| `wearables/epochs/epoch_3600s.parquet` | the same, averaged to hours (`--aggregate-to`) |
| `wearables/coverage/coverage_<E>s.parquet` | which days each session covers, one table per epoch length |
| `wearables/intervals.parquet` | one row per participant per night of detected sleep |
| `wearables/daily.parquet` | one row per participant per calendar day from the first complete day to the last, valid or not ([which days](../../user-guide/tables/canonical-tables.md#the-daily-table)) |
| `wearables/sessions.parquet` | one row per session: the visit of the participants file it was matched to |
| `wearables/qc/<participant>_qc_summary.json` | the quality record: checks on each recording and, for each session, what was read: its rates, the blocks dropped, the offsets from UTC, a refusal and its reason |
| `wearables/qc/eplus_deployment_reconciliation.json` | the sessions in each state, those too short, and the participants processed and refused |
| `wearables/_BUILD.json` | the [build record](../../user-guide/tables/canonical-tables.md#the-build-record): the command and settings that built the tables, with the two settings the index was built with and when it was built (`index_built_at`), the participants the build refused, and those it built without a sensor |
| `features/<configuration>/` | windowed features, only with `--with-features` |

The tables are `.parquet` files where `dataset_description.json` declares `TabularFileFormat` as
`parquet`, as above; where it declares `tsv` or `csv`, they have that extension. In every table,
`session_id` is the name the first command gave the session, such as `ZZZ_101-001-20240123T1000`,
not the code in the participants file's `session_id` column; the `sessions` table links the two.
Every time is local, taken from each file's own offset from UTC. Every value from a sensor left
out with `--sensors` is missing (`NaN`), never zero, and the `steps` column is always empty.
`temp_avg` averages the skin temperature readings from 25 to 40 °C, a range that is not an
option: a band off the wrist reads the room, and `temp_avg` is missing once it reads below
25 °C (the [temperature page](../../user-guide/sensors/temperature.md) says more). The columns are
described on [The canonical tables](../../user-guide/tables/canonical-tables.md).

## Options

A value that no recording could satisfy would otherwise come to light only once a participant's
recordings were read, and it would fail every participant, after `--overwrite` had cleared the
tables of an earlier run. So the command first checks each option's value by the rule the
processing applies to it, and stops with exit code 2 before anything is read or cleared, with a
message that names the option and the value as typed (`--calibration-min-hours: must be 0 or
more, not -1`). It refuses:

- `--min-wear-fraction-per-hour` outside 0 to 1, `--resample-hz` of 0 or below, and
  `--calibration-min-hours` below 0;
- `--min-session-hours` below 0, which no session is shorter than: `0` keeps every session;
- `--eda-temperature-range-c` out of order, whatever `--sensors` says, since the quality record
  also compares wear with it;
- with `eda` among `--sensors`, a skin conductance option out of its range: `--min-eda-coverage`
  outside 0 to 1, `--eda-range-us` out of order, `--eda-max-slew` of 0 or below,
  `--eda-max-gap-s` below one second (one sampling interval at 1 Hz, the slowest rate at which the
  device records skin conductance), `--min-eda-segment-s` of 9 seconds or less (fewer than the 10
  samples that the filter finding the responses needs at 1 Hz), and `--eda-dilation-s` or
  `--scr-amplitude-min-us` below 0;
- with `bvp` among `--sensors`, `--hr-range-bpm` out of order or with a lower bound of 0 or below,
  `--prv-window-length-s` below 1, and `--prv-min-window-quality` below 0 or above 1.

The skin conductance and pulse options are not checked when `--sensors` leaves their sensor out,
since they are not used.

### Choosing what to process

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder: the one the first command indexed. |
| `--min-block-s S` | required | Drop every block of signal shorter than S seconds. Must be above 0. Required by every run that reads signal: `--reconcile-only` does without it, and `--backfill-sessions` refuses it. |
| `--participants ID [ID …]` | every participant with a usable session | Process only these participants, by `participant_id`, not by code or session name. One with no usable session is refused by name (exit code 1). With `--overwrite`, the tables are rebuilt for these people only, and the command warns. |
| `--limit N` | none | Process the first N participants in sorted order, N at least 1: for a quick trial, not for sampling. |
| `--min-session-hours H` | `6.0` | Leave out sessions shorter than H hours. `0`, the lowest value, keeps every session: one shorter than the default `--wear-method`'s 60-minute window (5 minutes under `--wear-method detach`) is then set aside while it is processed, and one too short to fill one epoch (`--epoch-length-s`, a minute by default) is set aside under either method. A negative value is refused. |
| `--allow-stale-index` | off | Run even though the index is stale, on the sessions the old index describes. |
| `--source TEXT` | `<Acronym>_<model>` | The `source` written on every row. By default the study's `Acronym` and the device model the files record, such as `mystudy_EMBRACEPLUS`. |

Tables built for some participants only count as complete: a later run without `--overwrite` adds no
one and exits with 3, and `--overwrite` rebuilds them for those it names.

### Sensors

| Option | Default | Meaning |
|---|---|---|
| `--sensors NAME [NAME …]` | `accelerometer eda bvp` | The sensors to process, and so the signals decoded. `accelerometer` is required: it sets the epochs, wear and sleep. `eda` and `bvp` need the `e4` extra, which installs NeuroKit2. |

### Epochs and daily validity

| Option | Default | Meaning |
|---|---|---|
| `--epoch-length-s S` | `60` | Epoch length, in seconds: 1, 5, 10, 15, 30 or 60. |
| `--aggregate-to S` | `3600` | Also write the epochs averaged to S seconds (60, 300, 900, 1800 or 3600, and longer than the epoch length); `off` writes none. |
| `--metrics NAME [NAME …]` | `enmo mad` | The movement measures computed for each epoch. |
| `--min-wear-fraction-per-hour F` | `0.5` | The share of an hour, or of an epoch of the `--aggregate-to` table, that must be worn for it to count as worn: in `daily`'s `n_valid_hours`, in that table's `wear_flag`, and in the features `--with-features` computes. It does not change `is_valid_day`. |
| `--min-valid-hours-per-day H` | `16` | The hours of wear a day needs to be valid (`is_valid_day`): a whole number from 1 to 24. A day with no recording between two sessions has a row in `daily` with no wear, which would count as valid at 0, and above 24 no day could be valid, so 0 or below, more than 24, and a value with a fraction are refused (exit code 2). |
| `--signal-column NAME` | `enmo` | The epoch column swept by `--with-features`. |

### Accelerometer

| Option | Default | Meaning |
|---|---|---|
| `--calibration-min-hours H` | `72.0` | The hours of data the accelerometer's calibration fits first, from the start of each session, rounded up to the next multiple of 12 hours, and at least 12 (24 stays 24, 30 becomes 36, 0 becomes 12); the build record keeps the value given. 72 is the method's (van Hees et al. 2014) and scikit-digital-health's default. A session holding less than this is fitted on all its data if it holds at least 12 hours, and used as recorded if it does not. Whether each session was calibrated, and on how many hours, is in its participant's quality record. |
| `--wear-method NAME` | `accel_threshold` | How non-wear is detected: `accel_threshold` (van Hees, from movement alone) or `detach` (Vert et al. 2022, from movement and skin temperature; its thresholds were set on another device). Under `detach`, a session without temperature is set aside and the participant's other sessions are processed. |
| `--resample-hz HZ` | `nominal` | The sampling grid the signal is aligned to before calibration: `nominal` (the session's own rate, 32 or 64 Hz), a number above 0, or `off`. |
| `--day-window-base HOUR` | `12` | The hour of day at which each 24-hour sleep search starts. |
| `--day-window-period HOURS` | `24` | The length of each sleep search. Must be 24. |

### Skin conductance and pulse

| Option | Default | Meaning |
|---|---|---|
| `--eda-range-us LOW HIGH` | `0.05 60.0` | Plausible skin conductance, in microsiemens (Kleckner et al. 2018, rule 1). |
| `--eda-max-slew X` | `10.0` | Largest plausible change, in microsiemens per second (rule 2). |
| `--eda-temperature-range-c LOW HIGH` | `30.0 40.0` | Skin temperature that shows the band is worn, in °C (rule 3). The quality record also compares the accelerometer's wear with this range; `wear_flag` is not changed by it. |
| `--eda-dilation-s S` | `5.0` | Seconds either side of an invalid stretch also treated as invalid (rule 4). |
| `--min-eda-coverage F` | `0.5` | Share of an epoch's samples that must be valid for `eda_scl_mean` to be reported. |
| `--min-eda-segment-s S` | `60.0` | The shortest valid stretch analysed for skin-conductance responses. It must hold at least 10 samples, the fewest the filter finding the responses can process. The device records skin conductance at 1, 2, 3 or 4 Hz, so 9 or less, too short at 1 Hz, is refused before anything runs, whatever the rates of the sessions in the folder. |
| `--eda-max-gap-s S` | 1.5 sampling intervals | The longest gap in the samples still treated as continuous. The device records skin conductance at 1, 2, 3 or 4 Hz, so below one second, one interval at 1 Hz, is refused before anything runs, since a participant recorded at 1 Hz would fail, and so is 0 or below. A gap counts as a hole only when it is more than 0.5 % longer than the value, which holds a band whose clock runs a little slow; a recording whose clock runs more than 0.5 % slow needs a value longer than one interval. |
| `--scr-amplitude-min-us X` | `0.05` | The smallest skin-conductance response counted, in microsiemens. |
| `--hr-range-bpm LOW HIGH` | `30.0 200.0` | Plausible pulse rate, for `hr_avg` and pulse-rate variability alike. The default is the range of beat intervals the hrv-analysis library takes as plausible (the [pulse page](../../user-guide/sensors/pulse.md) says more). |
| `--no-bvp-quality` | off | Skip the pulse-quality check. While `--prv-min-window-quality` is above 0 it also leaves pulse-rate variability empty, since no window's quality is known. |
| `--prv-window-length-s S` | `300` | The window over which nightly pulse-rate variability is computed. |
| `--prv-min-window-quality F` | `0.9` | The mean pulse quality a window needs for its variability to be kept; `0` switches this rule off, and the window's other rules still apply. Below 0 or above 1 is refused before anything runs. |
| `--no-prv` | off | Skip nightly pulse-rate variability. |

### Running

| Option | Default | Meaning |
|---|---|---|
| `--batch-size N` | `5` | Participants written together. A stopped run loses at most one batch; a resumed run must use the same value, and another is refused. |
| `--workers N` | `1` | Participants processed at once, each in its own process. Faster, but uses more memory; the tables are the same. |
| `--overwrite` | off | Rebuild the tables even if they exist. |
| `--dry-run` | off | Say who would be processed and how much would be read, then stop. On tables that already exist it stops earlier, with exit code 3, unless `--overwrite` is given. |
| `--reconcile-only` | off | Count the sessions in each state, write the count, then stop. No signal is read, so `--min-block-s` is not needed. Into a folder that already holds tables, the file is their build's: a finished build's is left as it is, and for a build that has not finished, or that left no file, it is written from the build record. |
| `--backfill-sessions` | off | Write only the `sessions` table, from the index and the participants file, into finished tables that lack it; no signal is read. With `--overwrite` it replaces the table; with `--dry-run` it checks and writes nothing. It refuses `--min-block-s`, `--reconcile-only`, `--participants`, `--limit` and `--with-features`, which it would ignore. |

### Windowed features

| Option | Default | Meaning |
|---|---|---|
| `--with-features` | off | Also compute windowed features into `features/`. |
| `--max-gap-days N` | required with `--with-features` | The longest run of missing days a window may span. `0` suits EmbracePlus sessions. |
| `--cosinor-transform NAME` | required with `--with-features` | How the signal is transformed before the cosinor fit: `log_mg_plus_1` for `enmo`, `log1p` for a count, `raw`. |
| `--window-length DAYS` | `1` | Window length, in days. |
| `--window-step-size DAYS` | `1` | Step between windows, in days. |
| `--min-valid-days-per-window N` | `5` | Valid days a window needs for its circadian features; never fewer than 5. A window of one day, the default, cannot hold them, so its circadian features are not computed; descriptive features still are. The package's own default, which `check_tables` uses, is 7. |
| `--min-populated-profile-bins N` | `16` | Hours of the day (of 24) a window's average daily profile must cover. |

## From Python

The same run can be started from a notebook or a script, without leaving Python:
[`riseup.run.eplus.build`](../api/eplus.build.md) takes the dataset folder and the command's
options as keyword arguments, named as on the command line with their dashes as underscores
(`--min-block-s 60` is `min_block_s=60`, `--sensors accelerometer` is
`sensors=["accelerometer"]`, `--overwrite` is `overwrite=True`). It checks the folder, writes the
same tables and prints the same lines as the command, then returns a summary of the run.

```python
from riseup.preprocessing import read_canonical_tables
from riseup.run import eplus

outcome = eplus.build("my-study", min_block_s=60)
tables = read_canonical_tables("my-study", epoch_length_s=60)
```

`outcome["exit_code"]` is 0 when the tables were written; the outcome then also says how many
participants were written (`n_written`) and which this run refused, with the reason (`refused`); the
build record keeps those of every run of the build. It is 3
when the tables were already there, in which case nothing is written and the outcome holds no such
counts. A run that ends any other way raises [`riseup.run.CommandError`](../api/CommandError.md),
whose message quotes the lines the command printed last, which say why: the folder failed its
checks, the index is absent or stale, an option was refused, a participant failed, every participant
was refused, or another run is writing the folder. The error carries the exit code (`exit_code`) and
the run's outcome (`outcome`); when participants failed, the outcome names each one with its error
message (`failed`). An option the command does not have raises a `TypeError` that lists the options
it does have.

In a notebook that is all. In a script, a call with `workers` above 1 must sit under
`if __name__ == "__main__":`, because each worker process starts by running the script again (on
macOS and Windows, and on Linux from Python 3.14); a call outside it is refused before anything
runs, saying so.

```python
from riseup.run import eplus

if __name__ == "__main__":
    eplus.build("my-study", min_block_s=60, workers=4)
```

## When a run stops

A run that is stopped (Ctrl-C, the dashboard's Stop button, or the computer shutting down) can be
resumed: run the same command again, without `--overwrite`, and it continues from the last batch
written. A participant whose processing fails leaves their batch unwritten. The other
participants are still processed, and the run exits with 1. Fix the cause and run the command
again to retry those batches only. If the fix installs a different version of RISE UP,
scikit-digital-health or NeuroKit2, the resume is refused, because the tables would mix two
versions; rebuild with `--overwrite`.

A resume must also keep the batch size (`--batch-size`) and the participants. A batch already
written is recognised by its number, so with another batch size, or with other participants
(`--participants`, `--limit`, or a participants file that now lists others), a number could stand
for other people and the run could end as finished without someone who failed. Such a resume is
refused before anyone is processed, naming each difference: run it with the values it started with,
or rebuild with `--overwrite`. Only `--workers` may change.

A run that wrote no participant's tables left nothing to mix with: it stopped or failed before it
wrote a batch, or every participant it processed was refused (the run says so when it ends). The
next run then starts the build again, with the options and participants it is given, and says that
it does.

If the computer runs out of memory, close other programs or run again with fewer `--workers`; the
build resumes. Ctrl-C stops the run in the same way, and running the same command again resumes.

When the index has been built again, because recordings arrived, the participants file was
corrected or one of its two settings changed, tables made from the old index are not rebuilt by
themselves: the command refuses them, with exit code 1, and asks for `--overwrite`, which builds
them again.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | The tables were written, even if some participants were refused; or a dry run, a reconciliation or a back-fill of `sessions` finished. |
| 1 | Refused: the folder does not fit the layout, the index is absent or stale, the tables were made from an earlier index, no session is usable, a participant named in `--participants` has no usable session, a participant failed, every participant was refused, or a resume met different settings, versions, batch size or participants. |
| 2 | Bad options, found before anything was read or deleted: an option the command does not take, a required option missing (`--min-block-s`, or `--with-features` without `--max-gap-days` or `--cosinor-transform`), the `eplus` extra or NeuroKit2 not installed, a `--data-root` that does not exist (`error: no such dataset folder: <folder>`), or a value that would fail every participant ([Options](#options) lists them). |
| 3 | The tables already exist; nothing was done. Use `--overwrite` to rebuild. |
| 4 | Another run is writing this folder, or a model run is reading it. |
| 6 | The computer ran out of memory, while a participant was processed or while the tables were written, or a worker process ended without finishing, which most often has the same cause. Close other programs, or use fewer `--workers`; running the same command again resumes the build. |
| 130 | Interrupted with Ctrl-C. Running the same command again resumes the build. From Python the call raises `KeyboardInterrupt` instead. |
| 143 | Stopped by the dashboard's Stop button or a termination signal. Running the same command again resumes the build. A call from Python never returns or raises this code. |
