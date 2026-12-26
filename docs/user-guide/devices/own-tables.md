# Your own tables

Every part of RISE UP reads a study through four tables in one format, the
[*canonical tables*](../tables/canonical-tables.md): `epochs`, `coverage`, `intervals` and `daily`.
For an [Axivity](axivity.md), an [Empatica E4](e4.md) or an [Empatica EmbracePlus](eplus.md), RISE
UP builds them from the device's own files. For any other device, or for data that were processed
elsewhere, you can write the tables yourself, and from there RISE UP treats your study like any
other. This page says when to take that route, what you write and what RISE UP adds, and how to
write and check the tables, with an example you can run. In the dashboard the route is **My own
canonical tables**, on the Preprocess tab.

## When to take this route

Take it when no adapter covers your device. An *adapter* is the code that knows one device's
files: RISE UP has adapters for the [Axivity](axivity.md), the [Empatica E4](e4.md) and the
[Empatica EmbracePlus](eplus.md), and each starts from the raw recording. A wristband of another
make has none, and nor has a [consumer device](consumer.md), such as a smartwatch whose app
exports steps and heart rate for each minute or each hour.

Take it, too, when the processing is already done: the recordings went through the manufacturer's
software or a pipeline of your own, and you want to analyse those results as they are.

Either way, RISE UP then processes no signal. It does not detect sleep or non-wear, and it
recomputes nothing: what your tables hold is what your software produced, and RISE UP checks the
tables' format, never how the numbers were obtained. The canonical tables are **a common format,
not harmonised values**. Steps counted by two makes of device are two different measurements, and
the `source` column, which every row carries, is what keeps them apart. If you hold the raw
recordings of a device RISE UP has an adapter for, use the adapter instead: movement, wear and
sleep are then computed by the published methods that [Preprocessing](../preprocessing.md)
describes.

## What you write, and what RISE UP adds

You write up to three tables, and RISE UP adds the fourth. An *epoch* is a fixed slice of time, a
minute or an hour, say, summarised by one row. A *session* is one deployment of a device on a
participant; a study in which each person keeps one device throughout can leave `session_id`
empty.

| Table | One row per | Who writes it | Is it needed? |
|---|---|---|---|
| `epochs` | participant and epoch | you | Always: nothing can be read without it. |
| `coverage` | participant, session and calendar day that holds data | RISE UP, from `epochs` | By experiments, which read from it the days each person was recorded. |
| `intervals` | participant and night of sleep | you | Optional. It holds each night's sleep. |
| `daily` | participant and calendar day | you | Optional. It holds each day's wear time and whether the day is valid. |

`coverage` is never supplied. It says which days hold data, and from which epoch to which, and
RISE UP always derives it from `epochs`, so the two cannot disagree.

The tables live in the [*dataset folder*](../tables/dataset-folder.md), the folder that holds
everything about one study, under `wearables/`:

```text
my-own-tables/
├── dataset_description.json        declares the file format of the tables
├── participants.tsv                one row per participant
└── wearables/
    ├── epochs/
    │   └── epoch_3600s.parquet     named by the epoch length, here 3,600 s
    ├── coverage/
    │   └── coverage_3600s.parquet  added by RISE UP
    ├── intervals.parquet
    └── daily.parquet
```

`dataset_description.json` and the participants file are yours to supply too; the
[dataset folder](../tables/dataset-folder.md) page describes them. The description must declare
`Acronym` and `TabularFileFormat`, and can be as short as this file:

```json
{
  "Name": "My study",
  "Acronym": "mystudy",
  "TabularFileFormat": "parquet"
}
```

`TabularFileFormat` is the format the tables are saved in, `parquet`, `csv` or `tsv`, and is how
RISE UP knows which files to look for. `Acronym` is the study's short name. The check on this page
passes a folder that declares none, but an experiment refuses it, because every result records
which study it came from: declare it from the start.

A folder may hold `epochs` at more than one epoch length, a minute table and an hourly one, say.
Each is its own file, named by its length, with its own `coverage`.
[`riseup.preprocessing.aggregate_epochs`](../../reference/api/aggregate_epochs.md) makes a coarser
table from a finer one.

Every study's tables have the same columns, and a device fills only those it measures. `epochs`
has 18 columns, `intervals` 25 and `daily` 11; you write all of them, and leave empty the ones
your device does not measure. [The canonical tables](../tables/canonical-tables.md) page gives each
column's type, unit and meaning. Beyond its columns, `epochs` keeps a few rules, and they are what
the checks on this page enforce:

- every column is present and has its declared type, and times are local clock times with no time
  zone attached;
- `participant_id` and `source` are filled on every row, and identifiers hold only letters,
  digits, `.`, `_` and `-`, because they become file and folder names;
- there is one row per participant and `timestamp`, and each participant's rows are in time order;
- the table holds one epoch length, of 1, 5, 10, 15, 30, 60, 300, 900, 1,800 or 3,600 seconds, and
  every `timestamp` is the start of an epoch on the clock: an hourly epoch starts on the hour;
- two sessions of one participant do not overlap within a day.

`intervals` and `daily` keep the same rules about columns, types, `source` and identifiers, with
one row per participant and night (`night_date`) or day (`date`). In `intervals`, `sleep_onset` is
never after `wake_time`; in `daily`, each participant's rows are in date order and every `date` is
a calendar date, at midnight. A table with no rows passes: no data is a legitimate result.

Every time in the tables is a **local clock time**, the time the participant's clock showed, with no
time zone attached. A device or an app that exports times in UTC, or with a zone, therefore needs
them converted before the tables are written; a time that still carries a zone is not accepted.
Clock changes show in the tables as they did on the clock. On the night the clocks go forward, the
hour that was skipped has no row. On the night they go back, one hour occurs twice, and a table that
holds it twice has two rows for one participant and `timestamp`, which the checks refuse
(`key (participant_id, timestamp) must be unique`). RISE UP does not say how to write that hour:
its own adapter for the Empatica E4 refuses a participant whose session crosses it, because the hour
that repeats cannot be placed in local time without guessing.

The name of an `epochs` file gives the epoch length of its rows, and the check holds the two
together: hourly rows saved as `epoch_60s.parquet` fail it (`the file is named for epochs of 60 s
(epoch_60s), but its rows hold epochs of 3600 s`). The command that adds `coverage` reads only
three columns and goes by the name, so check the tables before adding it. How times, true-or-false
values and empty cells are written in a text file is under "From other software" below.

## Two ways to write the tables

```mermaid
flowchart LR
    A["Your tables<br/>in pandas"] --> W["write_canonical_tables<br/>checks, writes,<br/>adds coverage"]
    B["Your tables<br/>saved by other software"] --> C["riseup.run.coverage<br/>adds coverage"]
    W --> F["Dataset folder"]
    C --> F
    F --> K["riseup.run.check_tables<br/>checks the folder"]
```

The diagram shows the two ways into the dataset folder. From Python, one function checks your
tables, writes them and adds `coverage`. From any other software, you save the files yourself and
one command adds `coverage`. Both end with the same check of the whole folder.

### From Python: a worked example

Suppose a small study, two people wearing a wristband whose app exports, for each hour, the steps,
the mean heart rate and the number of minutes with a heart-rate reading. The example invents three
days of such an export. The second person's band recorded nothing on 4 March, so the export has no
rows for that day:

```python
>>> import numpy as np
>>> import pandas as pd
>>> hours = pd.date_range("2025-03-03", periods=72, freq="h")
>>> def exported(participant, hours):
...     return pd.DataFrame({
...         "id": participant,
...         "time": hours,
...         "steps": np.where((hours.hour >= 8) & (hours.hour < 22), 400.0, 0.0),
...         "heart_rate": np.where(hours.hour < 7, 58.0, 74.0),
...         "minutes_with_heart_rate": 55,
...     })
>>> export = pd.concat(
...     [exported("sub-01", hours), exported("sub-02", hours[hours.day != 4])],
...     ignore_index=True,
... )
>>> export.iloc[[0, 8, 96]]
        id                time  steps  heart_rate  minutes_with_heart_rate
0   sub-01 2025-03-03 00:00:00    0.0        58.0                       55
8   sub-01 2025-03-03 08:00:00  400.0        74.0                       55
96  sub-02 2025-03-05 00:00:00    0.0        58.0                       55
```

**Build `epochs`.** Each of the 18 columns is written. Steps and heart rate go to `steps` and
`hr_avg`; movement, temperature, skin conductance and sleep stage, which this wristband does not
report, stay empty. `source` names where the rows come from: RISE UP's own commands write the
study's short name, an underscore and the device, and so does the example. `wear_flag` says whether
the device was worn in the epoch, and may be empty where nothing can tell. An empty flag is not
counted as worn: `daily`, built below, then gives the day no wear time, and the day is not valid.
Here the flag comes from the minutes with a heart-rate reading, through
[`riseup.preprocessing.wear_from_coverage`](../../reference/api/wear_from_coverage.md): an hour
counts as worn when at least 20 of its 60 minutes hold a reading, the rule the
[consumer devices](consumer.md#wear-judged-from-coverage) page explains.

```python
>>> from riseup.preprocessing import wear_from_coverage
>>> epochs = pd.DataFrame({
...     "participant_id": export["id"],
...     "session_id": pd.NA,
...     "timestamp": export["time"],
...     "epoch_length_s": 3600,
...     "enmo": np.nan,
...     "mad": np.nan,
...     "steps": export["steps"],
...     "hr_avg": export["heart_rate"],
...     "temp_avg": np.nan,
...     "eda_scl_mean": np.nan,
...     "eda_valid_fraction": np.nan,
...     "eda_scr_count": np.nan,
...     "eda_scr_amplitude_sum": np.nan,
...     "bvp_quality_mean": np.nan,
...     "n_valid_minutes": export["minutes_with_heart_rate"],
...     "wear_flag": wear_from_coverage(export["minutes_with_heart_rate"], epoch_length_s=3600),
...     "sleep_stage": pd.NA,
...     "source": "mystudy_wristband",
... })
```

**Check the frame.**
[`riseup.preprocessing.assert_canonical_epochs`](../../reference/api/assert_canonical.md) runs every
check on a frame, before anything is saved. It returns nothing when the frame passes and raises a
`ValueError` that names the problem when it does not. This first attempt fails, because pandas gave
the text columns its general `object` type and `n_valid_minutes` a plain integer type:

```python
>>> from riseup.preprocessing import assert_canonical_epochs
>>> try:
...     assert_canonical_epochs(epochs)
... except ValueError as problem:
...     print(problem)
epochs: wrong dtype(s) -- participant_id: expected 'string', got 'object', … n_valid_minutes: expected 'Int64', got 'int64', …
```

The message lists each column with the type it needs, so the fix is one `astype`. The types that
allow an empty value (`string`, `Int64`, `boolean`) are pandas' own nullable types, which is why
they are spelled differently from `object` and `int64`.

```python
>>> epochs = epochs.astype({
...     "participant_id": "string",
...     "session_id": "string",
...     "n_valid_minutes": "Int64",
...     "sleep_stage": "string",
...     "source": "string",
... })
>>> assert_canonical_epochs(epochs)
```

**Build `daily`.** If your software exports its own daily summaries, write them into the 11 columns
of `daily`, as `epochs` was written above. Otherwise
[`riseup.preprocessing.build_daily_table`](../../reference/api/build_daily_table.md) computes the
table from one participant's epochs: the day's steps, the minutes worn, and whether the day is
valid, which by default means at least 16 hours worn. It reads wear from `wear_flag` alone, and
refuses epochs in which a `timestamp` appears twice or carries a time zone, before computing
anything.

```python
>>> from riseup.preprocessing import build_daily_table
>>> daily = pd.concat(
...     [build_daily_table(person) for _, person in epochs.groupby("participant_id")],
...     ignore_index=True,
... )
>>> daily[["participant_id", "date", "steps_total", "wear_minutes", "is_valid_day"]]
  participant_id       date  steps_total  wear_minutes  is_valid_day
0         sub-01 2025-03-03       5600.0        1440.0          True
1         sub-01 2025-03-04       5600.0        1440.0          True
2         sub-01 2025-03-05       5600.0        1440.0          True
3         sub-02 2025-03-03       5600.0        1440.0          True
4         sub-02 2025-03-04          NaN           0.0         False
5         sub-02 2025-03-05       5600.0        1440.0          True
```

The second person's 4 March has a row, with no steps and no wear, and is not a valid day.
`build_daily_table` gives a row to every calendar day between the first and the last that the
participant's recording covers in full, a day in between with no data included. A day on which a
recording, or a session, starts or ends part-way has no row: a recording from 10:00 on 3 March to
15:00 on 5 March gives one row, for 4 March. [The canonical tables](../tables/canonical-tables.md)
page describes the columns.

**Make the folder and write the tables.** The folder needs its description first, because the
description says which file format to write. `Acronym` is the study's short name, the one `source`
starts with. The participants file here has two columns; yours holds whatever you know about each
person.

```python
>>> import json
>>> from pathlib import Path
>>> folder = Path("my-own-tables")
>>> folder.mkdir(exist_ok=True)
>>> description = {"Name": "My study", "Acronym": "mystudy", "TabularFileFormat": "parquet"}
>>> _ = (folder / "dataset_description.json").write_text(json.dumps(description, indent=2))
>>> people = pd.DataFrame({"participant_id": ["sub-01", "sub-02"], "age": [34, 41]})
>>> people.to_csv(folder / "participants.tsv", sep="\t", index=False)
```

[`riseup.preprocessing.write_canonical_tables`](../../reference/api/write_canonical_tables.md) takes
the tables by name. It runs the checks on every table before it writes anything, so a table that
fails leaves the folder untouched, and it builds `coverage` from `epochs` itself:

```python
>>> from riseup.preprocessing import write_canonical_tables
>>> written = write_canonical_tables({"epochs": epochs, "daily": daily}, folder)
>>> for name, path in written.items():
...     print(name, "->", path.as_posix())
epochs -> my-own-tables/wearables/epochs/epoch_3600s.parquet
coverage -> my-own-tables/wearables/coverage/coverage_3600s.parquet
daily -> my-own-tables/wearables/daily.parquet
```

Two things about this function are worth knowing. It refuses a `coverage` table passed to it,
since `coverage` is always derived. And it never replaces a table that is already in the folder
unless you say so: a second call like the one above is refused, naming the tables that are there,
and writes nothing. To replace them, pass `overwrite=True`; to add a table the folder lacks, pass
that table alone. A table the folder holds in another format, such as `daily.csv` beside the
Parquet tables written here, is refused with its name, with or without `overwrite`, and never
deleted.

**Read them back.**
[`riseup.preprocessing.read_canonical_tables`](../../reference/api/read_canonical_tables.md) returns
the folder's tables as frames, as it does for every study. `coverage` has one row for each day that
holds data, with the day's first epoch, the end of its last, and how many epochs it has:

```python
>>> from riseup.preprocessing import read_canonical_tables
>>> tables = read_canonical_tables(folder)
>>> tables["coverage"][["participant_id", "date", "first_epoch", "last_epoch_end", "n_epochs"]]
  participant_id       date first_epoch last_epoch_end  n_epochs
0         sub-01 2025-03-03  2025-03-03     2025-03-04        24
1         sub-01 2025-03-04  2025-03-04     2025-03-05        24
2         sub-01 2025-03-05  2025-03-05     2025-03-06        24
3         sub-02 2025-03-03  2025-03-03     2025-03-04        24
4         sub-02 2025-03-05  2025-03-05     2025-03-06        24
```

The second person has two rows, not three. This is the difference between the two tables: `daily`
gave 4 March a row that says the day is not valid, while `coverage` lists only the days that hold
data, so 4 March is not in it.

### Sleep: the `intervals` table

A study with sleep data writes `intervals` the same way, one row per participant and night, and
passes it under the name `intervals`. The example above has none, so look at a night of the
`longitudinal` demo dataset, whose invented wristband reports sleep:

```bash
python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4
```

```python
>>> demo = read_canonical_tables("riseup-demo-longitudinal")
>>> night = demo["intervals"].iloc[1]
>>> night[night.notna()]
participant_id                         demo-001
session_id                               ses-01
night_date                  2025-01-13 00:00:00
sleep_onset                 2025-01-14 00:33:00
wake_time                   2025-01-14 08:05:00
TST                                       427.0
WASO                                       25.0
sleep_efficiency                          94.47
midpoint                    2025-01-14 04:19:00
night_qc_pass                              True
night_qc_flags
source              demo_longitudinal_wristband
Name: 1, dtype: object
```

This is the night that began on the evening of 13 January: the person fell asleep at 00:33, woke at
08:05, slept 427 minutes in all (`TST`) and was awake for 25 minutes in between (`WASO`). The demo
fills 12 of the 25 columns and leaves the other 13 empty, such as the time taken to fall asleep,
which its wristband does not report. Two columns carry a quality check of the night. `night_qc_pass`
has the type `bool`, which has no empty value, so every night must say whether it passed;
`night_qc_flags` names the checks that failed, and is an empty text, as here, when none did.
`is_valid_day` in `daily` is a `bool` too.
[`riseup.preprocessing.assert_canonical_intervals`](../../reference/api/assert_canonical.md) checks
a frame of nights, and
[`riseup.preprocessing.assert_canonical_daily`](../../reference/api/assert_canonical.md) a frame of
days, as `assert_canonical_epochs` checks epochs.

### From other software

The tables need not come from Python. Save each one from R, or from any software, as a file at
the path the tree above shows, in the format `dataset_description.json` declares, with the
canonical column names. With `"TabularFileFormat": "csv"` the files are
`wearables/epochs/epoch_3600s.csv`, `wearables/intervals.csv` and `wearables/daily.csv`.

A `csv` file holds only text, so RISE UP reads each column as the type the column is declared to
have, and refuses a value that does not fit rather than guess what it meant. The refusal names
the table, the column and how many rows. Identifiers stay text, so `001` is read as `001`, as the
participants file reads it. Three things are yours to get right, and R's defaults get the first
wrong:

- **Write every time in full, as text**: `2025-03-03 00:00:00`, or `2025-03-03T00:00:00`. R's
  `write.csv` writes a time at midnight as the date alone, `2025-03-03`, and the other times in
  full; such a column is refused (`'timestamp' holds 672 time(s) written as the date alone among
  times written in full`). A time written with a zone, such as the `2025-03-03T00:00:00Z` of
  `readr::write_csv`, is refused too. In R, format the column before writing it:
  `format(x, "%Y-%m-%d %H:%M:%S")`. The two date columns, `date` and `night_date`, may hold the
  date alone.
- **A missing value is an empty cell**, or `NA` as R writes it.
- **Fill the two true-or-false columns that cannot be empty**: `is_valid_day` in `daily` and
  `night_qc_pass` in `intervals`. They hold `True` or `False` on every row; R's `TRUE` and `FALSE`,
  and `1` and `0`, are read as the same. An empty cell or an `NA` in either is refused
  (`'is_valid_day' is missing on 3 row(s)`), since a day nobody judged is not a good one.

The participants file has its own rule: in it a missing value is an empty cell or `n/a`, and `NA` is
read as text. The [dataset folder](../tables/dataset-folder.md#how-its-types-are-kept) page
describes it.

Tables written this way have no `coverage`. Three commands, in this order, check the tables and
add it:

```bash
python -m riseup.run.check_tables --data-root <folder>
python -m riseup.run.coverage --data-root <folder> --apply
python -m riseup.run.check_tables --data-root <folder>
```

The check comes first because it checks every column of every table, where the `coverage`
command reads only three columns of `epochs` (the participant, the session and the timestamp) and
checks only those. The first check warns that `coverage` is not present; the second should report
it as `[ok  ]`. The
`coverage` command writes the table beside `epochs` and recomputes nothing; without `--apply` it
only says what it would do. The
[`python -m riseup.run.coverage` page](../../reference/commands/coverage.md) runs it on an example
and lists its options. On the Preprocess tab, the same step is the button **Add which days hold
data**.

## Checking the tables

A table that looks right can still break a later step: rows out of order, a timestamp at half past
the hour in an hourly table, an identifier with a space in it. One command checks the whole folder
in one run, without changing anything:

```bash
python -m riseup.run.check_tables --data-root my-own-tables
```

On the folder the example wrote, it prints:

```text
reading 1 of 1 shard(s) (~0.0 MiB)
Checking the canonical tables of my-own-tables: passes
  [WARN] intervals: Not present. Optional: sleep and day-level views need it.
  [ok  ] epochs at 3600 s: Meets the standard (120 rows read).
  [ok  ] coverage at 3600 s: Meets the standard (5 rows read).
  [ok  ] daily: Meets the standard (6 rows read).
  [ok  ] participants file: Present and meets the standard.
```

Each line is one check. `[ok  ]` passed. `[WARN]` is something you may want and can do without:
here the folder has no `intervals` table, so there is no sleep to show. `[FAIL]` is a problem that
stops later steps, with the reason beside or under it, and the command then exits with 1 instead
of 0. The first line says how much was read: a *shard* is one of the files a large table can be
split into, and a table saved as one file counts as one shard. The command also checks the
participants file and, when the folder holds them, its labels and splits. For each table it names
the first rule the table breaks, so a table with several problems takes several rounds of fixing
and checking. The
[`python -m riseup.run.check_tables` page](../../reference/commands/check_tables.md) explains every
line of the report, shows a report that fails, and lists the options. On the Preprocess tab, the
same check is the button **Check my tables**.

The check can be run at three moments, with the same rules each time:

- on a frame, before saving: `assert_canonical_epochs`, `assert_canonical_intervals` and
  `assert_canonical_daily`, as in the example;
- when reading: `read_canonical_tables(folder, validate=True)` checks each table it returns, which
  is the option to use on tables that other software wrote;
- on the whole folder: `python -m riseup.run.check_tables`.

One difference matters for tables saved by other software. When RISE UP reads a file, it sets each
column to its declared type before checking, so a `csv` file, in which everything is text, passes
when its values can be read as those types; a value that cannot is refused, as "From other
software" says. A frame given to an `assert_canonical_*` function, or to `write_canonical_tables`,
is checked as it is, and must already have the declared types, as the example showed.

## What the rest of RISE UP then needs

Once the folder passes, nothing later asks where the tables came from. What each later step needs
is the same as for any study:

- **Looking at the data** needs the tables alone: the dashboard's Explore tab and
  `read_canonical_tables` work without a participants file.
- **Features** are computed from `epochs`. See [Features](../features.md).
- **Study design**, which groups and labels people, needs the participants file.
  See [Study design](../study-design.md).
- **Experiments** need `coverage` and the description's `Acronym`, and a supervised one also needs
  a label file and a split. See [Experiments and models](../experiments.md).

## How long it takes

Writing and checking are quick, because nothing is computed. On an Apple M4 Pro, writing the
example's tables takes well under a second, and `python -m riseup.run.check_tables` takes about
two seconds on the example's folder and on the four-person `longitudinal` demo, which holds 16,051
hourly rows.
