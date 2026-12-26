# `python -m riseup.run.axivity`

Process a study's Axivity recordings (AX3 and AX6) into the
[canonical tables](../../user-guide/tables/canonical-tables.md). The command reads each session's
`.cwa` file, turns the raw acceleration into one row per minute (an *epoch*), detects sleep and
non-wear, and writes the four canonical tables (`epochs`, `coverage`, `intervals` and `daily`) under
the [dataset folder](../../user-guide/tables/dataset-folder.md)'s `wearables/` directory. It stops
there: windowed features are a separate step, available here behind `--with-features`. What the
device records, and what is worth knowing about its tables, is on the
[Axivity page](../../user-guide/devices/axivity.md).

```bash
python -m riseup.run.axivity --data-root <folder> [options]
```

## An example

On a study's folder the command needs no option but the folder:

```bash
python -m riseup.run.axivity --data-root <folder>
```

It expects the folder laid out as follows (the names are invented):

```text
<folder>/
├── dataset_description.json      declares Acronym and TabularFileFormat
├── participants.tsv              optional
└── sourcedata/
    ├── sub-001/                  one session: wearable/ directly inside
    │   └── wearable/
    │       ├── sub-001.cwa       the recording
    │       └── meta.json         declares RecordingTimezone
    └── sub-002/                  several sessions: one ses-… folder each
        ├── ses-01/
        │   └── wearable/         one .cwa file and one meta.json
        └── ses-02/
            └── wearable/         one .cwa file and one meta.json
```

The demo datasets hold no Axivity recordings, so no example can show this command building
tables: the [E4 command's example](e4.md#an-example) shows a build from start to finish, and an
Axivity build prints the same two lines for each participant and ends, as that one does, with
the list of the tables written.

What does run on a demo dataset is the command's first step. Before it reads any recording, the
command checks the folder against the layout above and prints a report: every requirement, and
whether the folder meets it. To see the report, make the demo dataset of the `sessions` kind, which
holds invented Empatica E4 files (the demo datasets are introduced in
[Getting started](../../getting-started.md#make-a-demo-dataset)):

```bash
python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
```

Then run the Axivity command on it. The example uses the command's Python form
([below](#from-python)), in which a run that is refused raises an error that can be caught:

```python
>>> from riseup.run import CommandError, axivity
>>> try:
...     axivity.build("riseup-demo-sessions")
... except CommandError as error:
...     print("exit code:", error.exit_code)
Checking riseup-demo-sessions against the Axivity adapter: FAILS (1 problem(s))
  [ok  ] dataset_description.json: declares Acronym "demo_sessions", TabularFileFormat "parquet" and DeploymentRegime "episodic".
  [ok  ] subjects: 4 sub-* folder(s).
  [FAIL] session layout: each session needs sub-XX/[ses-YY/]wearable/ holding exactly one .cwa file.
           - expected exactly one .cwa file in …, found 0
           …
  [ok  ] participants file: 4 row(s), conformant.
exit code: 1
```

The demo's description declares what the command needs, its four participant folders are found,
and its participants file is valid. The requirement that fails is the one an E4 folder cannot meet:
none of its sessions holds a `.cwa` file. Under a failed requirement the report names the folders
at fault, up to ten, and counts the rest; here the first `…` stands for the folder,
`riseup-demo-sessions/sourcedata/sub-demo-001/ses-01/wearable`, and the second for the same line for
each of the other three participants. With a requirement failed the command stops, with exit code
1, having read no recording and written nothing. On a folder that passes, the report has one more
line, for the `meta.json` files, and, when a participant has several sessions, another saying
whether any two of them overlap in time (a warning, which does not stop the command:
[below](#which-recordings-are-processed)); then the build begins.

## What the folder must hold

The recordings are under `sourcedata/`, one folder per participant, named `sub-` followed by
anything; the folder's name is the participant's `participant_id`. A folder whose name does not
start with `sub-` is not looked at. Inside a participant's folder is either one `wearable/`
folder, for a participant with one session, or one `ses-…` folder per session, each with its own
`wearable/` folder; never both.

Each `wearable/` folder holds exactly one `.cwa` file and a file named `meta.json`, which you
write yourself, one for each session. The recording's name is free, and its extension may be in
either case (`.cwa` or `.CWA`). `meta.json` must declare `RecordingTimezone`, the IANA time zone
the device's clock was set in (such as `Europe/London`), because the `.cwa` file does not record
it. It should also declare `ManufacturersModelName` (`AX3` or `AX6`), the second half of the
`source` written on every row, and `accelRange`, the range the device was set to, in *g*. The
file records its range too, and the two must agree ([below](#which-recordings-are-processed)).

`dataset_description.json` must declare `TabularFileFormat` and `Acronym`, the first half of
`source`, unless `--source` is given; a `DeploymentRegime`, if declared, must be `episodic` or
`continuous`. The check described above reads the file first, and fails on a field that is missing
or wrong, naming it and what to write
([The dataset folder](../../user-guide/tables/dataset-folder.md#when-a-field-is-missing-or-wrong)
shows the report).

The participants file is optional: the folder names say whose each recording is. One that is
present must be a valid participants file, or the check fails. Without one the tables are
written, and the check's report says that none was supplied.

## Which recordings are processed

The folders are the list of what to process: every `sub-…` folder under `sourcedata/`, or those
named with `--participants`. A name given to `--participants` that is not one of those folders is refused
before anything is read (exit code 1). The participants file plays no part in the choice. To leave
a recording out, move its folder out of `sourcedata/` and build again with `--overwrite`.

Some recordings cannot be processed as they stand, and the command treats them in one of three
ways. A session it cannot judge is *set aside*: left out, named in a warning and in its
participant's quality record (`sessions_set_aside`, with the reason), while the participant's
other sessions are processed. A participant it declines by rule is *refused*: left out, with the
reason printed, and the tables are completed without them. A participant whose processing fails
for any other reason holds the tables back until the cause is dealt with
([When a run stops](#when-a-run-stops)). The cases worth knowing:

| Case | What happens |
|---|---|
| A session too short to fill one epoch (`--epoch-length-s`, a minute by default), with either `--wear-method` | Set aside before any session is processed: its samples, counted at their own rate, cover less than one epoch, so no row could be made from it. A participant with no session left is refused. |
| A session shorter than the window the non-wear method judges wear over: 60 minutes with the default `--wear-method` (`accel_threshold`), 5 minutes with `--wear-method detach` | Set aside: the method cannot judge a session that does not fill its window. A participant with no session left is refused. |
| A session whose `meta.json` declares an `accelRange` other than the range its file records | The participant is refused, with a message naming both values: which one is wrong is for the study to find out. Correct it, then build again with `--overwrite`. |
| Two sessions of one participant that overlap in time, by the device's clock, or that meet inside one minute | The participant is refused before any of their recordings is read, with a message naming both sessions with their first and last times: both would give a row for the same minute, and RISE UP does not choose between two recordings. The folder check names them first, as a warning, and the other participants are built. Keep one session, by moving the other's folder out of `sourcedata/`, then build again with `--overwrite`. Sessions that meet on the minute, one ending at 10:02:00 and the next beginning then, pass. Under `--participants`, a participant not named is neither read nor refused. |
| A file that is not a `.cwa` recording, or whose header is damaged or cut | The participant fails (`not a CWA file`). Damaged data blocks, by contrast, are left out and counted, and the recording is processed. |

The overlap check reads only the first and last blocks of each file, and only for participants
with several sessions; a file it cannot read there is left to the build, which reports it. A
refused participant has no row in the tables and no quality record: the refusal is printed as it
happens and again in the summary at the end of the run, and kept in the build record
(`participants_refused`), which lists every participant the build refused, in every run of a build
that was stopped and resumed. When every participant is refused, the tables are left unfinished
and the command exits with 1.

When the build has finished, the command names every recording in which more than 1 % of the
samples have an axis at the limit of the range the file records, often the sign of a faulty
axis, and removes nothing.

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `wearables/epochs/epoch_60s.parquet` | one row per participant per minute |
| `wearables/epochs/epoch_3600s.parquet` | the same, averaged to hours (`--aggregate-to`) |
| `wearables/coverage/coverage_<E>s.parquet` | which days each session covers, one table per epoch length |
| `wearables/intervals.parquet` | one row per participant per night of detected sleep |
| `wearables/daily.parquet` | one row per participant per calendar day from the first complete day to the last, valid or not ([which days](../../user-guide/tables/canonical-tables.md#the-daily-table)) |
| `wearables/qc/<participant>_qc_summary.json` | the participant's [quality record](../../user-guide/tables/canonical-tables.md#the-quality-records): the checks made on each of their recordings |
| `wearables/_BUILD.json` | the [build record](../../user-guide/tables/canonical-tables.md#the-build-record): the command and settings that built the tables, and the participants the build refused |
| `features/<configuration>/` | windowed features, only with `--with-features` |

The tables are written in the format the folder declares (`TabularFileFormat`); `parquet` is
shown. The columns of sensors the Axivity does not have (pulse, skin conductance, steps) are
missing (`NaN`), never zero.

With the default options the command ends with a note that `mad` is not carried to the hourly copy
of `epochs`. It is expected: `mad` measures the movement within each minute, and has no meaning
averaged over an hour, so the hourly copy leaves it empty.

## Options

A value that no recording could satisfy would otherwise come to light only once a participant's
recordings were read, and it would fail every participant, after `--overwrite` had cleared the
tables of an earlier run. So the command first checks each option's value by the rule the
processing applies to it, and stops with exit code 2, naming the option, before anything is read
or cleared. It refuses `--min-wear-fraction-per-hour` outside 0 to 1, `--resample-hz` of 0
or below, and `--calibration-min-hours` below 0.

### Choosing what to process

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder. |
| `--participants ID [ID …]` | every `sub-…` folder under `sourcedata/` | Process only these participants, by folder name (`sub-001 sub-002`); a name that is no such folder is refused. With `--overwrite`, the tables are rebuilt for these people only, and the command warns. |
| `--source TEXT` | `<Acronym>_<ManufacturersModelName>` | The `source` written on every row. |

The option's old name, `--subjects`, still works, with a warning, on the command line and as
`subjects=` in Python; a later release will drop it. Giving both names is refused.

Tables built for some participants only count as complete: a later run without `--overwrite`
adds no one and exits with 3, and `--overwrite` rebuilds them for those it names.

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
| `--wear-method NAME` | `accel_threshold` | How non-wear is detected: `accel_threshold` (van Hees, from movement alone) or `detach` (Vert et al. 2022, from movement and temperature; its thresholds were set on another device's skin-adjacent sensor, and the Axivity's temperature is the device's own). |
| `--resample-hz HZ` | `nominal` | The sampling grid the signal is aligned to before calibration: `nominal` (each recording's own rate), a number above 0, or `off`. |
| `--day-window-base HOUR` | `12` | The hour of day at which each 24-hour sleep search starts. |
| `--day-window-period HOURS` | `24` | The length of each sleep search. Must be 24. |
| `--calibration-min-hours H` | `72.0` | The hours of data the accelerometer's calibration fits first, from the start of each session, rounded up to the next multiple of 12 hours, and at least 12 (24 stays 24, 30 becomes 36, 0 becomes 12); the build record keeps the value given. 72 is the method's (van Hees et al. 2014) and scikit-digital-health's default. A session holding less than this is fitted on all its data if it holds at least 12 hours, and used as recorded if it does not. Whether each session was calibrated, and on how many hours, is in its participant's quality record. |

### Running

| Option | Default | Meaning |
|---|---|---|
| `--batch-size N` | `5` | Participants written together. A stopped run loses at most one batch; a resumed run must use the same value, and another is refused. |
| `--workers N` | `1` | Participants processed at once, each in its own process. Faster, but uses more memory; the tables are the same. |
| `--overwrite` | off | Rebuild the tables even if they exist. |

### Windowed features

| Option | Default | Meaning |
|---|---|---|
| `--with-features` | off | Also compute windowed features into `features/`. |
| `--max-gap-days N` | required with `--with-features` | The longest run of missing days a window may span. `0` suits a study with one continuous recording per participant. |
| `--cosinor-transform NAME` | required with `--with-features` | How the signal is transformed before the cosinor fit: `log_mg_plus_1` for `enmo`, `log1p` for a count, `raw`. |
| `--window-length DAYS` | `5` | Window length, in days, from 1 to 28. Five, because an Axivity recording typically spans about a week. |
| `--window-step-size DAYS` | `1` | Step between windows, in days. |
| `--min-valid-days-per-window N` | `5` | Valid days a window needs for its circadian features. Never fewer than 5. The package's own default, which `check_tables` uses, is 7. |
| `--min-populated-profile-bins N` | `16` | Hours of the day (of 24) a window's average daily profile must cover. |

## From Python

The same run can be started from a notebook or a script, without leaving Python:
[`riseup.run.axivity.build`](../api/axivity.build.md) takes the dataset folder and the command's
options as keyword arguments, named as on the command line with their dashes as underscores
(`--participants sub-001 sub-002` is `participants=["sub-001", "sub-002"]`, `--overwrite` is
`overwrite=True`). It checks the folder, writes the same tables and prints the same lines as the
command, then returns a summary of the run.

```python
from riseup.preprocessing import read_canonical_tables
from riseup.run import axivity

outcome = axivity.build("my-study", epoch_length_s=30)
tables = read_canonical_tables("my-study", epoch_length_s=30)
```

`outcome["exit_code"]` is 0 when the tables were written; the outcome then also says how many
participants were written (`n_written`). It is 3 when the tables were already there, in which case
nothing is written and the outcome says nothing about participants. A run that ends any other way
raises [`riseup.run.CommandError`](../api/CommandError.md), whose message quotes the lines the
command printed last, which say why: the folder failed its checks, an option was refused, a
participant failed, or another run is writing the folder. The error carries the exit code
(`exit_code`) and the run's outcome (`outcome`); when participants failed, the outcome names each
one with its error message (`failed`). An option the command does not have raises a `TypeError` that
lists the options it does have. The tables are read back with
[`riseup.preprocessing.read_canonical_tables`](../api/read_canonical_tables.md).

In a notebook that is all. In a script, a call with `workers` above 1 must sit under
`if __name__ == "__main__":`, because each worker process starts by running the script again (on
macOS and Windows, and on Linux from Python 3.14); a call outside it is refused before anything
runs, saying so.

```python
from riseup.run import axivity

if __name__ == "__main__":
    axivity.build("my-study", workers=4)
```

## When a run stops

A run that is stopped (Ctrl-C, the dashboard's Stop button, or the computer shutting down) can be
resumed: run the same command again, without `--overwrite`, and it continues from the last batch
written. A resume with other settings is refused, saying which setting differs, because the
tables would mix two builds.

A participant whose processing fails leaves their batch unwritten. The other participants are
still processed, the failure is printed with its reason, and the run exits with 1. Fix the cause
and run the command again to retry those batches only; or move the participant's folder out of
`sourcedata/` and rebuild with `--overwrite`. If the fix installs a different version of
RISE UP or scikit-digital-health, the resume is refused, because the tables would mix two
versions; rebuild with `--overwrite`. NeuroKit2 is not used for an Axivity, so installing or
removing it does not.

A resume must also keep the batch size (`--batch-size`) and the participants. A batch already
written is recognised by its number, so with another batch size, or with other participants
(`--participants`, or participants' folders added to or removed from `sourcedata/`), a number could
stand for other people and the run could end as finished without someone who failed. Such a resume
is refused before anyone is processed, naming each difference: run it with the values it started
with, or rebuild with `--overwrite`. Only `--workers` may change.

A run that wrote no participant's tables left nothing to mix with: it stopped or failed before it
wrote a batch, or every participant it processed was refused (the run says so when it ends). The
next run then starts the build again, with the options and participants it is given, and says that
it does.

If the computer runs out of memory, close other programs, or run again with fewer `--workers`; the
build resumes.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | The tables were written. Participants refused by rule, if any, are named in the output and left out. |
| 1 | Refused: the folder does not fit the layout, `--participants` names a folder that is not there, a participant failed, every participant was refused, or a resume met different settings, versions, batch size or participants. |
| 2 | Bad options, found before anything was read or cleared: an option the command does not take, a required option missing (`--with-features` without `--max-gap-days` or `--cosinor-transform`), a `--data-root` that does not exist (`error: no such dataset folder: <folder>`), or a value that would fail every participant ([Options](#options) lists them). |
| 3 | The tables already exist; nothing was done. Use `--overwrite` to rebuild. |
| 4 | Another run is writing this folder, or a model run is reading it. |
| 6 | The computer ran out of memory, while a participant was processed or while the tables were written, or a worker process ended without finishing, which most often has the same cause. Close other programs, or use fewer `--workers`; running the same command again resumes the build. |
| 130 | Interrupted with Ctrl-C. Running the same command again resumes the build. A call from Python raises `KeyboardInterrupt` instead, after the same line. |
| 143 | Stopped by the dashboard's Stop button or another termination signal. Running the same command again resumes the build. A call from Python never returns or raises this code. |
