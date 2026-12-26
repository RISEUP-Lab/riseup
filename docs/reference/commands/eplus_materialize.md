# `python -m riseup.run.eplus_materialize`

Index a study's Empatica EmbracePlus recordings: the first of the two commands that process this
device. The EmbracePlus exports many Avro files, filed by day under a *code* (the identifier
Empatica's export files a participant's data by), and nothing in the export says which files make up
one *session* (one deployment of a band on a participant) or whose it is. This command opens every
file once, cuts the files into sessions, matches each session to a *visit* (a row of the
participants file: an occasion on which a participant was given a band), and writes what it found,
the *segment index*, under the [dataset folder](../../user-guide/tables/dataset-folder.md)'s
`cache/` directory. It copies no signal and writes no
[canonical table](../../user-guide/tables/canonical-tables.md):
[`python -m riseup.run.eplus`](eplus.md) reads the index and builds the canonical tables. Why the
work is split in two is explained on the [Empatica EmbracePlus](../../user-guide/devices/eplus.md)
page.

```bash
python -m riseup.run.eplus_materialize --data-root <folder> --gap-hours <hours> --join-tolerance-days <days> [options]
```

The command needs the `eplus` extra, which installs fastavro, the library that reads Avro files:

```bash
pip install "riseup[eplus]"
```

Without it the command refuses at once, with exit code 2, before it reads or deletes anything,
and says which extra to install. Only `--status`, which opens no file, runs without it.

## An example

```bash
python -m riseup.run.eplus_materialize --data-root <folder> --gap-hours 6 --join-tolerance-days 7
```

The two values have no default, and 6 and 7 are examples only: with them, a gap of more than
6 hours between the files of one band starts a new session, and a session is matched to a visit
no more than 7 days from the days it covers. `<folder>` is a dataset folder with Empatica's
export under `sourcedata/`, laid out as the export lays it out, and a participants file with one
row per visit:

```text
<folder>/
├── dataset_description.json
├── participants.tsv              one row per visit: participant_id, session_id, device_sn, timestamp
└── sourcedata/
    └── <site>/
        └── <study>/
            └── participant_data/
                └── 2024-01-23/                one folder per day
                    └── ZZZ_101-X00001/        <code>-<serial number>
                        └── raw_data/
                            └── v<n>/
                                └── <site>-<study>-ZZZ_101_<start>.avro
```

The demo datasets hold no EmbracePlus recordings, so no example here can run this command to its
end; the example on the [`python -m riseup.run.e4` page](e4.md) shows a build from start to
finish. What can be shown is what the command checks first. The demo dataset of the `sessions`
kind holds invented E4 recordings:

```bash
python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
```

Called on it, the command checks the folder against the EmbracePlus layout, reports each
requirement as met or not, and refuses. The call below is the command's Python form (see
[From Python](#from-python)), which raises an error when the command refuses:

```python
>>> from riseup.run import CommandError, eplus_materialize
>>> try:
...     eplus_materialize.build("riseup-demo-sessions", gap_hours=6, join_tolerance_days=7)
... except CommandError as error:
...     print("exit code:", error.exit_code)
dataset folder        : riseup-demo-sessions
--gap-hours           : 6
--join-tolerance-days : 7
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

The first three lines repeat the folder and the two settings. The check then lists what the
EmbracePlus needs. The E4 demo has a valid description and a participants file, but no Avro
files, and its participants file lacks two of the four columns, so the command stops with exit
code 1 before it opens any file, and writes nothing. The last line of the check is a warning, not
a failure: there is no index yet, which is what this command is for. It names the command that
builds one, with the two settings left for you to fill in.

On a folder that passes, the command goes on. It lists the files (how many, their size, how many
codes), says whether an index already exists, and opens the files. It ends with a summary: the
number of sessions in each of four states, with their size and hours; how many visits of the
participants file were matched; how many codes on disk the file does not list; and how many files
record a code or a serial number that differs from their folder's. Its last line is
`Wrote <folder>/cache/`.

## What the folder must hold

The command checks the folder before it opens any file, and stops with exit code 1 unless all of
these hold:

- `dataset_description.json` declares `TabularFileFormat`, and a `DeploymentRegime`, if it
  declares one, is `episodic` or `continuous`
  ([The dataset folder](../../user-guide/tables/dataset-folder.md#when-a-field-is-missing-or-wrong)
  shows what the check prints when a field is missing or wrong);
- `sourcedata/` holds at least one Avro file on the layout shown above;
- there is a valid participants file (`.tsv`, `.csv` or `.parquet`; what makes one valid is on
  [The dataset folder](../../user-guide/tables/dataset-folder.md)) with the columns
  `participant_id`, `session_id`, `device_sn` and `timestamp`, and a `timestamp` that is a date,
  with or without a time of day, on every row;
- at least one code on disk is listed in the participants file's `session_id` column.

In the participants file each row is a visit: `session_id` holds the code the band recorded under
(the `<code>` of the folder `<code>-<serial number>`), `device_sn` the band's serial number or its
last three characters, and `timestamp` the date and time of the visit, in local time. The
[Empatica EmbracePlus](../../user-guide/devices/eplus.md) page shows an example.

The check also warns, without stopping, about what will not be used: a visit with no usable
`device_sn`, which matches no session; a code on disk that the participants file does not list;
and a file under `raw_data/` that is not a recording. It warns too when two
bands recorded under a code the participants file lists have serial numbers that end in the same
three characters. RISE UP tells the bands of one code apart by those characters only, so it
cannot say whose each band's sessions are: the index is built, and the second command refuses
each participant listed under that code, before reading any of their signal, and builds the
others. The warning names the participants, the code and the bands. To build them, remove that
code's rows from the participants file (its recordings are then left out), or keep one band's
folders under the code and process the other band's in a dataset folder of its own; then build
the index again, with `--overwrite`.

This command writes no table, but the second command needs the description, so it is checked
here, before the files are opened rather than after. The index needs no `Acronym`, so a
description that declares none is only warned of: the second command will need it, or its
`--source`.

## Which recordings are indexed

Every Avro file on the layout is indexed, whether or not the participants file lists its code. A
file is on the layout when its folder is
`sourcedata/<site>/<study>/participant_data/<YYYY-MM-DD>/<code>-<serial number>/raw_data/v<n>/`
and its name is `<site>-<study>-<code>_<start>.avro`, where the site and the study are numbers,
the code is the folder's, and the start is ten digits. A code may contain hyphens; the serial
number is what follows the last one. Any other file under `raw_data/` is reported as *stray* and
not read. The export's other folders, `digital_biomarkers/` and `metadata/`, are ignored.

The command then cuts the files into sessions (`--gap-hours`), matches each session to a visit
(`--join-tolerance-days`), and gives each session one of four states: `matched`,
`extra_deployment`, `unknown_code` or `ambiguous`. The two rules, what each state means and how
to check a choice of the two settings are on the
[Empatica EmbracePlus](../../user-guide/devices/eplus.md#how-recordings-become-sessions) page.
Every session is kept in the index with its state. Only the `matched` ones are processed by
`python -m riseup.run.eplus`, and the others are never given a participant.

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `cache/segments.parquet` | one row per file and *stream* (RISE UP's word for one signal of one file): the file's path and size, the stream's start, rate and number of samples, the file's offset from UTC, and the session the file belongs to |
| `cache/deployments.parquet` | one row per session, with the columns below |
| `cache/reconciliation.json` | the recordings and the participants file compared in both directions: the sessions in each state, the visits no session was matched to, the codes the file does not list |
| `cache/_MANIFEST` | what the index was built from: the two settings, the number of recordings, a fingerprint of the participants file, and when it was built. It is written last, and an index without it does not count as built |
| `cache/segments/parts/` | while the command runs, one file per code already opened; removed when the index is complete |

The command writes nothing outside `cache/`, and the two tables are ordinary Parquet files, which
`pandas.read_parquet` reads. The columns of `cache/deployments.parquet` are:

| Column | Holds |
|---|---|
| `deployment_id` | the session's name: its code, the last three characters of the serial number and its start in UTC to the minute, such as `ZZZ_101-001-20240123T1000`. It becomes the `session_id` of the canonical tables |
| `code`, `device_sn`, `device_sn_suffix` | the code and the serial number, from the folder's name, and the serial number's last three characters |
| `start_utc`, `end_utc`, `duration_h` | the first and last sample of the session, in UTC, and the hours between them |
| `gap_before_h` | the hours since the previous session of the same code and band; empty for the first |
| `n_files`, `n_bytes` | the session's files and their size |
| `timezone_offsets_s`, `n_timezone_offsets` | the offsets from UTC, in seconds, that the session's files state, and how many differ |
| `reconciliation` | the session's state |
| `participant_id`, `visit_date` | the participant and the date of the visit the session was matched to; empty unless the state is `matched` |
| `visit_offset_days` | the days from that visit to the session: 0 for a visit on a day the session covers, negative when the session begins after the visit (−3 for three days after), positive when it ends before it; empty unless the state is `matched` |

## Options

### What to index

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder, with the Avro files under `sourcedata/`. |
| `--gap-hours H` | required | A gap wider than H hours between consecutive files of one code and band starts a new session. Must be above 0. It decides how many sessions there are. `--status` does without it. |
| `--join-tolerance-days D` | required | A visit further than D days from the days a session covers is not matched to it. `0` matches only a visit on a day the session covers. It decides whose each session is. `--status` does without it. |

Neither setting has a default, because the right value depends on how the study was run. Both
are kept in `cache/_MANIFEST`. To check a choice, build the index, read
`cache/deployments.parquet` (the gaps in `gap_before_h`, the states in `reconciliation`, the
distances in `visit_offset_days`), and build again with other values and `--overwrite`.

### Running

| Option | Default | Meaning |
|---|---|---|
| `--workers N` | every CPU | Processes that open the files at once, one code each: a whole number above 0. `1` opens them in the command's own process. From Python the default is 1 (see [From Python](#from-python)). |
| `--overwrite` | off | Delete `cache/` and build the index again, opening every file. Without it, a current index is left alone (exit code 3) and a stale one stops the run (exit code 1). |
| `--dry-run` | off | Check the folder, list the files with their size, say whether the index is current, then stop. No file is opened and nothing is written. |
| `--status` | off | Say whether the index is current and what its manifest records, then stop. Unlike the other runs, it does not stop at a folder that fails its check, and it runs without the `eplus` extra and without `--gap-hours` and `--join-tolerance-days` (given, the index is compared with them too). |

## From Python

The same run can be started from a notebook or a script, without leaving Python:
[`riseup.run.eplus_materialize.build`](../api/eplus_materialize.build.md) takes the dataset
folder and the command's options as keyword arguments, named as on the command line with their
dashes as underscores (`--gap-hours 6` is `gap_hours=6`, `--overwrite` is `overwrite=True`). It
checks the folder, writes the same index and prints the same lines as the command, then returns a
summary of the run.

```python
from riseup.run import eplus, eplus_materialize

eplus_materialize.build("my-study", gap_hours=6, join_tolerance_days=7)
eplus.build("my-study", min_block_s=60)
```

The summary is a dictionary: `exit_code`, `command` (the run as a command line), `runner`,
`finished_utc` and `peak_rss_bytes`. Its `exit_code` is 0 when the index was built, or when a dry
run or a status report finished, and 3 when the index was already current and nothing was done. A
run that ends any other way raises [`riseup.run.CommandError`](../api/CommandError.md), whose
message quotes the lines the command printed last, which say why, and whose `exit_code` is the
command's: the folder failed its check, the index is stale, an option was refused (the `eplus`
extra not being installed among them), another run is writing the folder, or the computer ran out
of memory. An option the command does not have raises a `TypeError` that lists the options it
does have.

One default differs from the command's: from Python the files are opened in one process, unless
`workers` says otherwise, so a plain call runs anywhere, in a notebook or a script. With `workers`
above 1, each worker process starts by running the script again (on macOS and Windows, and on
Linux from Python 3.14), so in a script the call must sit under `if __name__ == "__main__":`; a
call outside it is refused before anything runs, saying so.

```python
from riseup.run import eplus_materialize

if __name__ == "__main__":
    eplus_materialize.build("my-study", gap_hours=6, join_tolerance_days=7, workers=8)
```

## When it stops or refuses

A run that is stopped (Ctrl-C, the dashboard's Stop button, or the computer shutting down) can be
resumed: run the same command again, without `--overwrite`. The codes whose files were all opened
before the stop are not opened again. A stop ends the worker processes at once, without waiting
for the codes they were opening.

If the computer runs out of memory, which can also show as a worker process ending without
finishing, close other programs or run again with fewer `--workers`; the run resumes.

The index describes the folder it was built from. It is *stale* when it was built with another
`--gap-hours` or `--join-tolerance-days`, when the participants file has changed in any way since,
when the number of recordings (the Avro files on the layout) has changed, or when it was built by a
version of RISE UP that lays the index out differently. The command does not
build over a stale index: it says what differs and stops with exit code 1. Run it again with
`--overwrite`, which deletes `cache/` and opens every file again.

Tables already built by `python -m riseup.run.eplus` do not follow the index. After you build
the index again, because recordings arrived, the participants file was corrected or a setting
changed, build the tables again too, with that command's own `--overwrite`; without it, that
command refuses, with exit code 1, saying the tables were made from an earlier index.

`--status` and `--dry-run` change nothing, so either is a safe way to see where a folder stands.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | The index was built; or a dry run or a status report finished. |
| 1 | Refused: the folder does not fit the layout, the index is stale (build it again with `--overwrite`), or a file or the participants file could not be used. |
| 2 | Bad options: a required option is missing, a value is out of range, a `--data-root` that does not exist (`error: no such dataset folder: <folder>`), or the `eplus` extra is not installed. Nothing was read or deleted. |
| 3 | The index is already current; nothing was done. `--overwrite` builds it again. |
| 4 | Another run is writing this folder, or a model run is reading it. |
| 6 | The computer ran out of memory, or a worker process ended without finishing, which most often has the same cause. Close other programs, or use fewer `--workers`; running the same command again resumes. |
| 130 | Interrupted with Ctrl-C. Running the same command again resumes. From Python the call raises `KeyboardInterrupt` instead. |
| 143 | Stopped by the dashboard's Stop button or a termination signal. Running the same command again resumes. A call from Python never returns or raises this code. |
