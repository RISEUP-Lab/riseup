# `python -m riseup.run.check_tables`

Check that the tables of a [dataset folder](../../user-guide/tables/dataset-folder.md) are ready for
the rest of RISE UP. The command is meant for a study that
[brings its own tables](../../user-guide/devices/own-tables.md), and it runs on any dataset folder.
It reads the [canonical tables](../../user-guide/tables/canonical-tables.md) (`epochs`, `coverage`,
`intervals` and `daily`) and runs on them the checks that RISE UP's own commands run on the tables
they write. It also checks the participants file and, when the folder holds them, the files of the
later steps: label files, which say which group each person belongs to, and splits, which divide the
participants into the sets a model is trained and evaluated on. It reports on every table and file
in one list, and it only reads: nothing in the folder is changed.

```bash
python -m riseup.run.check_tables --data-root <folder> [options]
```

## An example

The demo dataset of the `longitudinal` kind holds four invented people who wear a wristband for 24
weeks, with hourly tables that RISE UP wrote. Make it, then check it:

```bash
python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4
python -m riseup.run.check_tables --data-root riseup-demo-longitudinal
```

```text
reading 1 of 1 shard(s) (~0.2 MiB)
Checking the canonical tables of riseup-demo-longitudinal: passes
  [ok  ] last build: Finished … (build …).
  [ok  ] epochs at 3600 s: Meets the standard (16,051 rows read).
  [ok  ] coverage at 3600 s: Meets the standard (672 rows read).
  [ok  ] intervals: Meets the standard (601 rows read).
  [ok  ] daily: Meets the standard (672 rows read).
  [ok  ] participants file: Present and meets the standard.
  [ok  ] participants.json: Present and meets the standard (10 columns described, 4 with Levels).
```

The first line says how much is about to be read. A *shard* is one of the files a large table can be
split into, each holding some of the participants; a table saved as one file, as here, counts as one
shard. The second line is the verdict, and each line after it is one check. `epochs at 3600 s` is
the table of hourly *epochs*, the fixed slices of time that one row each summarises. The command
exits with 0, since nothing failed; on an Apple M4 Pro it takes about two seconds on this dataset.
The `last build` line appears because RISE UP built these tables and kept a
[build record](../../user-guide/tables/canonical-tables.md#the-build-record); a folder of tables you
wrote yourself has no such line.

## What the folder must hold

Two things are required: a `dataset_description.json` that declares `TabularFileFormat` (`parquet`,
`csv` or `tsv`), which tells the command where the tables are, and an `epochs` table. Everything
else is checked when it is there.

```text
riseup-demo-longitudinal/
├── dataset_description.json        declares TabularFileFormat
├── participants.tsv                checked when present
├── participants.json               checked when present
└── wearables/
    ├── epochs/
    │   └── epoch_3600s.parquet     required
    ├── coverage/
    │   └── coverage_3600s.parquet  expected: a warning says how to add it
    ├── intervals.parquet           optional
    └── daily.parquet               optional
```

The [dataset folder](../../user-guide/tables/dataset-folder.md) page describes the files, and
[The canonical tables](../../user-guide/tables/canonical-tables.md) every column.

## What it checks

Each line of the report is one check, with one of three marks. `[ok  ]` passed. `[WARN]` is
something missing or unusable that only some later steps need. `[FAIL]` is a problem that stops
later steps; **only a `[FAIL]` changes the verdict and the exit code**. The reason is on the line
or listed under it, up to ten items for each check.

| Line of the report | What is checked | A problem is |
|---|---|---|
| `last build` | When RISE UP built the tables: that its last build finished. An unfinished build may have left the tables of an earlier one. | `[FAIL]` |
| `dataset folder` | Printed only when the tables cannot be found: `dataset_description.json` is missing, or declares no `TabularFileFormat` among `parquet`, `csv` and `tsv`. | `[FAIL]` |
| `epochs` | Printed only when no `epochs` table is found at any epoch length, which includes the case of the line above. | `[FAIL]` |
| `epochs at <E> s` | The table of epochs of E seconds is there, is finished, can be read, keeps the rules of the format, and its rows are epochs of E seconds, as its file's name says. One line for each epoch length the folder holds. | `[FAIL]` |
| `coverage at <E> s` | The same, for the `coverage` table of that epoch length. | `[FAIL]`; `[WARN]` when it is absent |
| `intervals`, `daily` | The same, for each. | `[FAIL]`; `[WARN]` when it is absent |
| `participants file` | The file is there and can be read as a participants file. | `[WARN]` |
| `participants.json` | When present: each entry describes a column of the participants file, and the column's values fit it. | `[WARN]` |
| `participants file, undescribed columns` | In a `tsv` or `csv` participants file: a column that `participants.json` does not describe, whose values are numbers except for a marker of a missing value such as `NA`, so that it is read as text. | `[WARN]` |
| `sessions` | When the folder holds a [`sessions`](../../user-guide/tables/canonical-tables.md#the-sessions-table) table: it lists every *session* of `coverage` (a session is one deployment of a device on a participant), and agrees with the participants file. | `[FAIL]`, also when the tables cannot be found; `[WARN]` when it disagrees only with the participants file |
| `covariates file` | When present: the file and its description can be read and agree. | `[WARN]` |
| `labels/<name>.parquet` | Each label file is read as an experiment reads it, and held to its entry in the catalogue of labels. | `[WARN]` |
| `splits/<name>` | Each split is read as an experiment reads it, and agrees with the record written when the split was fixed. | `[WARN]` |
| `splits/<name>_control_care.parquet` | When a split has this optional table, which describes each matched control's health care before the start they are compared on, it holds a value for every control and was written for this split. | `[WARN]` |
| `splits/<name>_control_windows.parquet` | When a split has this optional table, which holds dated stretches of the matched controls' lives (the weeks before an exam, for example), its windows are of the split's own controls, follow what the table declares, and were written for this split. | `[WARN]` |

The rules of the format are those of
[`riseup.preprocessing.assert_canonical_epochs`](../api/assert_canonical.md) and its companions for
the other tables, and [Your own tables](../../user-guide/devices/own-tables.md) lists them: the
columns and their types, one row per participant and time, rows in time order, one epoch length,
timestamps on the clock. A message about one of the canonical tables gives counts and never a
participant's identifier; several end by saying how to find the rows yourself. The label files, the
covariates file and the splits belong to later steps. See
[The outcome tables](../../user-guide/tables/outcome-tables.md).

Three things about how the tables are read are worth knowing.

**Stored types are converted before the check.** When RISE UP reads a table, it sets each column
to its declared type, so a `csv` file, or a `parquet` file whose columns have plain types, passes
if its values fit. A value that does not fit is a `[FAIL]` line that names the column and how many
rows: text in a column of numbers, a time with a time zone, an empty cell in `is_valid_day`. The
same frame given to `assert_canonical_epochs` in Python is refused until its types are the
declared ones.

**A large table is sampled.** When a table is stored as several shards, the command reads three of
them by default, spread across the table, so that checking a large study stays a small read. The
report then says so. On a copy of the demo saved as four shards, one participant in each, the
lines read:

```text
reading 3 of 4 shard(s) (~0.3 MiB)
…
  [ok  ] epochs at 3600 s: Meets the standard (12,040 rows read, from 3 of its 4 parts).
```

A problem in a shard that was not read is not found. `--shards 0` reads every shard. It matters only
for tables written in several shards, as
[`riseup.preprocessing.write_canonical_tables`](../api/write_canonical_tables.md) writes them when
given `persons_per_shard`: check those once with `--shards 0` before relying on them. A table saved
as one file is one shard, and is read whole whatever `--shards` says.

**A `csv` or `tsv` file is read as its columns' types, and nothing is guessed.** An identifier stays
text, so `001` is read as `001`. A time is written as a date and a time of day with no time zone,
`2025-03-03 08:00:00`; a column that writes some midnights as the date alone (`2025-03-03`) and
other times in full, as R's `write.csv` does, fails. `is_valid_day` and `night_qc_pass` say `True`
or `False` (or `TRUE`, `1`, `0`) on every row, so an empty cell or `NA` there fails.
[Your own tables](../../user-guide/devices/own-tables.md#from-other-software) says how to save each
from other software.

## A report that fails

To see a failure, save the demo's `epochs` the way another tool might, newest rows first, into a
new folder with nothing else in it but a description:

```python
>>> import json
>>> from pathlib import Path
>>> from riseup.preprocessing import read_canonical_tables
>>> epochs = read_canonical_tables("riseup-demo-longitudinal", tables=["epochs"])["epochs"]
>>> newest_first = epochs.sort_values("timestamp", ascending=False)
>>> folder = Path("my-check_tables")
>>> (folder / "wearables" / "epochs").mkdir(parents=True, exist_ok=True)
>>> newest_first.to_parquet(folder / "wearables" / "epochs" / "epoch_3600s.parquet", index=False)
>>> description = {"Name": "A copy of the demo", "Acronym": "mycopy", "TabularFileFormat": "parquet"}
>>> _ = (folder / "dataset_description.json").write_text(json.dumps(description))
```

```bash
python -m riseup.run.check_tables --data-root my-check_tables
```

```text
reading 1 of 1 shard(s) (~0.1 MiB)
Checking the canonical tables of my-check_tables: FAILS (1 problem(s))
  [WARN] coverage at 3600 s: Not present: the tables were written outside RISE UP's writers. It is derived from the epochs, without recomputing anything: python -m riseup.run.coverage --data-root my-check_tables --apply
  [WARN] intervals: Not present. Optional: sleep and day-level views need it.
  [WARN] daily: Not present. Optional: sleep and day-level views need it.
  [FAIL] epochs at 3600 s: Does not conform to the canonical schema.
           - epochs: 'timestamp' must be monotonically increasing within each participant_id; not sorted for 4 participant(s). The participant_ids are deliberately not shown; sort with df.sort_values(['participant_id', 'timestamp']).
  [WARN] participants file: Not usable as it stands; exploring still works, grouping and labels do not.
           - no participants.{parquet,csv,tsv} at my-check_tables. The participants table is supplied by the dataset owner; preprocessing does not produce it.
```

The command exits with 1. One check failed: the rows of `epochs` are not in time order within
each participant, and the message says how to sort them. The four warnings do not count towards
the verdict. The first ends with the command that adds the missing `coverage` table;
[`python -m riseup.run.coverage`](coverage.md) is that command's page. The folder has no
`intervals`, no `daily` and no participants file, and the report says what each absence costs.

The report covers every table and file in one run, but for each table it names only the first
rule the table breaks. A table with several problems therefore takes several rounds: fix what is
named, then run the command again, until it passes.

## Counting the windows the tables can hold

Most analyses work on *windows*: runs of whole days of one participant, a week, say. Before
choosing a window length, it helps to know how many windows of that length the recorded days can
hold. `--unit-lengths` adds that count to the report, from the `coverage` table; the report calls
a window a *unit*.

```bash
python -m riseup.run.check_tables --data-root riseup-demo-longitudinal --unit-lengths 1,7,28 --max-gap-days 0
```

After the report above, the command prints:

```text
units per length (non-overlapping, max_gap_days=0; units lie on whole calendar days of one session)
   3600 s, L=1  : 672 units, 4 participants, 24 sessions; circadian features not applicable (L below min_valid_days_per_window)
   3600 s, L=7  : 96 units, 4 participants, 24 sessions
   3600 s, L=28 : 24 units, 4 participants, 24 sessions
```

Each of the four people has six sessions of 28 days. That gives 24 windows of 28 days, 96 of seven
days and 672 of one day. Windows are laid end to end without overlapping, never cross from one
session into the next, and use only days recorded from midnight to midnight. `--max-gap-days` is
the longest run of days with no data that a window may still span; `0` allows none. The note on
the first line says that a one-day window is too short for the measures of the daily rhythm,
which by default need seven valid days.

## What it writes

Nothing. The command reads the folder and prints its report.

## From Python

The rules the command applies to the tables can be run from Python too. On a frame, before it is
saved, `assert_canonical_epochs`,
[`riseup.preprocessing.assert_canonical_intervals`](../api/assert_canonical.md) and
[`riseup.preprocessing.assert_canonical_daily`](../api/assert_canonical.md) return nothing when the
frame passes and raise a `ValueError` naming the problem when it does not. On a folder,
[`riseup.preprocessing.read_canonical_tables`](../api/read_canonical_tables.md) with `validate=True`
checks each table as it reads it, and raises at the first one that fails.

## Options

### Choosing what to read

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder. |
| `--shards N` | `3` | How many shards of each table to read, spread across the table. `0` reads every shard. A table saved as one file is always read whole. |

### Counting windows

| Option | Default | Meaning |
|---|---|---|
| `--unit-lengths L,L` | none | Also count the windows the recorded days can hold at each of these lengths, in whole days, separated by commas (`1,7,28`). |
| `--max-gap-days N` | required with `--unit-lengths` | The longest run of days with no data that a window may span. |
| `--epoch-length-s S` | every epoch length with a complete `coverage` table | Count windows for the tables of this epoch length only, in seconds. |

### Large reads

RISE UP works out how much a command will read before it reads, and refuses a read above a limit
unless you allow it. On a research platform that monitors how much data is read, a very large
read should be a choice, never an accident.

| Option | Default | Meaning |
|---|---|---|
| `--byte-budget-gib GIB` | 3 GiB | Refuse to read more than this many GiB. |
| `--force-full-read` | off | Read whatever the size. |

## When it stops or refuses

**The read is over the limit.** The command says how much it would read and exits with 2, before
reading anything. Read fewer shards with `--shards`, raise `--byte-budget-gib`, or add
`--force-full-read`.

**`--unit-lengths` has nothing to count on.** Without `--max-gap-days` the command prints its
report, then says the option is needed and exits with 2. It does the same when the folder has no
complete `coverage` table, naming the command that adds one.

**The folder has no description.** With no `dataset_description.json`, or for a folder that does
not exist, the command cannot tell where the tables are. It reports that in three `[FAIL]` lines,
`dataset folder`, `epochs` and `sessions`, the first of which names the missing file, and exits
with 1.

A table that cannot be read is no reason to stop: a value that does not fit its column's type is
that table's `[FAIL]` line, with the reason, and the report goes on. For a time with a time zone,
in a `parquet` file or written as `2025-03-03T00:00:00Z` in a `csv` file, the line reads:

```text
  [FAIL] epochs at 3600 s: Does not conform to the canonical schema.
           - epochs: 'timestamp' holds 16,051 time(s) with a time zone; the canonical tables hold local clock times with no zone, such as 2025-03-03 08:00:00: convert the times to local time and remove the zone
```

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Nothing failed. Warnings do not change the code. |
| 1 | At least one check failed, or a table could not be read. |
| 2 | Bad options, a `--data-root` that does not exist (`error: no such dataset folder: <folder>`), a read over the limit, or `--unit-lengths` with nothing to count on. |
| 6 | The computer ran out of memory while reading. Close other programs, or read fewer shards with `--shards`. |
| 130 | Interrupted with Ctrl-C. Run it again. |
| 143 | Stopped by a termination signal. Run it again. |

Two codes of the commands that write never arise here, because this one writes nothing: 3, for
tables that already exist, and 4, for another run writing the folder. The dashboard's Stop button
sends no termination signal here either: its **Check my tables** button runs the check without
starting this command.
