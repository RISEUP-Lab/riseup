# `python -m riseup.run.coverage`

Add the `coverage` table to a [dataset folder](../../user-guide/tables/dataset-folder.md) whose
tables were written without it. `coverage` is the
[canonical table](../../user-guide/tables/canonical-tables.md#the-coverage-table) that says which
days hold data. An *epoch* is the fixed slice of time, an hour, say, that one row of the `epochs`
table summarises, and a *session* is one deployment of a device on a participant. `coverage` has one
row for each day on which a participant has at least one epoch in a session, with the day's first
epoch, the end of its last, and how many there are. Later steps read it to find the days each person
was recorded. It is never supplied: RISE UP always derives it from `epochs`, so the two cannot
disagree.

Every RISE UP command that writes `epochs` writes `coverage` with it, and so does
[`riseup.preprocessing.write_canonical_tables`](../api/write_canonical_tables.md), so most folders
never need this command. The folder that does is one of
[tables you saved yourself](../../user-guide/devices/own-tables.md) from other software.
[`python -m riseup.run.check_tables`](check_tables.md) reports such a folder with a warning,
`coverage at 3600 s: Not present` for an hourly table, which ends with the command to run: this one.

```bash
python -m riseup.run.coverage --data-root <folder> [options]
```

Without `--apply` the command is a dry run: it says what it would do and writes nothing.

## An example

The demo dataset of the `longitudinal` kind holds four invented people who wear a wristband for 24
weeks, with hourly tables that RISE UP wrote. Its `coverage` is already there, so on it the
command finds nothing to do:

```bash
python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4
python -m riseup.run.coverage --data-root riseup-demo-longitudinal
```

```text
dataset folder : riseup-demo-longitudinal
epoch lengths  : 3600 s

======================================================================
  PLAN (from listings and parquet footers)
======================================================================
   3600 s :    0 file(s) to derive, reading 0.0 MiB of epoch keys

nothing to do: every epochs file already has its coverage.
```

To see the command at work, save the demo's `epochs` the way other software would, as one file in
a new folder with nothing else in it but a description:

```python
>>> import json
>>> from pathlib import Path
>>> from riseup.preprocessing import read_canonical_tables
>>> epochs = read_canonical_tables("riseup-demo-longitudinal", tables=["epochs"])["epochs"]
>>> folder = Path("my-coverage")
>>> (folder / "wearables" / "epochs").mkdir(parents=True, exist_ok=True)
>>> epochs.to_parquet(folder / "wearables" / "epochs" / "epoch_3600s.parquet", index=False)
>>> description = {"Name": "A copy of the demo", "Acronym": "mycopy", "TabularFileFormat": "parquet"}
>>> _ = (folder / "dataset_description.json").write_text(json.dumps(description))
```

The dry run now has something to plan:

```bash
python -m riseup.run.coverage --data-root my-coverage
```

```text
dataset folder : my-coverage
epoch lengths  : 3600 s

======================================================================
  PLAN (from listings and parquet footers)
======================================================================
   3600 s :    1 single file to derive, reading 0.1 MiB of epoch keys

  DRY RUN -- nothing read but footers, nothing written. Re-run with --apply.
```

The first two lines name the dataset folder and each epoch length it holds, here 3,600 seconds.
The plan says how many files of `epochs` have no `coverage` yet
and how much the command will read to make it; it is drawn up from the list of files and the size
information inside them, without reading a row. The command reads only the three columns that say
who was recorded when, which the output calls the *epoch keys*: `participant_id`, `session_id` and
`timestamp`. With `--apply` it does the work:

```bash
python -m riseup.run.coverage --data-root my-coverage --apply
```

```text
dataset folder : my-coverage
epoch lengths  : 3600 s

======================================================================
  PLAN (from listings and parquet footers)
======================================================================
   3600 s :    1 single file to derive, reading 0.1 MiB of epoch keys
   3600 s : wrote 1 file(s) in 0.0 min; coverage is now complete
```

The folder now holds `wearables/coverage/coverage_3600s.parquet`, and the command exits with 0.
On an Apple M4 Pro the run takes about two seconds for these 16,051 hourly rows. Running it again
finds nothing to do. The table it wrote is the one the demo's own `coverage`
holds, 672 rows, a row for each of the 168 days of each of the four people:

```python
>>> coverage = read_canonical_tables("riseup-demo-longitudinal", tables=["coverage"])["coverage"]
>>> len(coverage)
672
>>> coverage[["participant_id", "session_id", "date", "first_epoch", "last_epoch_end", "n_epochs"]].head(3)
  participant_id session_id       date first_epoch last_epoch_end  n_epochs
0       demo-001     ses-01 2025-01-13  2025-01-13     2025-01-14        24
1       demo-001     ses-01 2025-01-14  2025-01-14     2025-01-15        24
2       demo-001     ses-01 2025-01-15  2025-01-15     2025-01-16        24
```

Each of these three days is recorded from its first midnight to the next, in 24 hourly epochs.

## What the folder must hold

A `dataset_description.json` that declares `TabularFileFormat` (`parquet`, `csv` or `tsv`), and
the `epochs` tables under `wearables/epochs/`, one for each epoch length. Nothing else is read.

```text
my-coverage/
├── dataset_description.json        declares TabularFileFormat
└── wearables/
    ├── epochs/
    │   └── epoch_3600s.parquet     read: three columns
    └── coverage/
        └── coverage_3600s.parquet  written by this command
```

## Which tables are processed

By default the command works on every epoch length the folder holds, and on every file of
`epochs` that has no `coverage` beside it. A file whose `coverage` is already there is left alone,
so the command can be run again at any time, and a run that was stopped continues where it
stopped. `--overwrite` makes it write `coverage` again for files that have one, which is what to
do after changing an `epochs` table by hand.

The command reads three columns of `epochs` and nothing else: `participant_id`, `session_id` and
`timestamp`. Before anything is read it checks that the table has all three, and with `--apply` it
holds them to the rules of the canonical tables on those columns before writing: every row names
a participant, no `timestamp` is missing, no row is repeated, and every `timestamp` starts an epoch
on the clock (on the hour, in an hourly table). A table that lacks any other column, or whose rows
are out of order, still gets its `coverage`. Run `python -m riseup.run.check_tables` to check the
tables themselves, before this command and again after it.

A large table may be stored as several files, each holding some of the participants, called
*shards*. The command then writes one shard of `coverage` for each shard of `epochs`, and
`--shards` limits a run to some of them, so a very large study can be done in several runs.

An `epochs` table that is part-way through being rebuilt, with its old single file beside the
shards of an unfinished build, is refused in every mode, the dry run included: finish the build
first, or remove the unfinished shards.

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `wearables/coverage/coverage_<E>s.<format>` | `coverage` for the epochs of E seconds, in the folder's own file format, when `epochs` is one file |
| `wearables/coverage/coverage_<E>s/` | the same as one shard for each shard of `epochs`, when `epochs` is stored as shards |

Nothing is written without `--apply`, and no other table is touched.

## Checking a `coverage` table that is there

`--verify` builds `coverage` again from `epochs`, in memory, and compares it with what the folder
holds. It writes nothing, and needs no `--apply`:

```bash
python -m riseup.run.coverage --data-root riseup-demo-longitudinal --verify
```

```text
dataset folder : riseup-demo-longitudinal
epoch lengths  : 3600 s
   3600 s : verifying 1 file(s), reading about 0.1 MiB
           single file: matches
```

When a table is stored as shards, `--verify` checks five of them, spread across the table, or the
number you give (`--verify 2`). A file that no longer agrees with its `epochs` is reported as
`DIFFERS from the coverage of its epochs`, and the command exits with 1: the `epochs` changed
after `coverage` was written. Write it again with `--apply --overwrite`.

## Options

### Choosing what to work on

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder. |
| `--epoch-length-s S` | every epoch length the folder holds | Work on the tables of this epoch length only, in seconds: a whole number above 0. |
| `--shards RANGE` | every shard | Work on these shards only: `0-79`, or `0-9,20`. It has no effect on a table saved as one file. |

### Writing

| Option | Default | Meaning |
|---|---|---|
| `--apply` | off | Write `coverage`. Without it the command prints its plan and stops. |
| `--overwrite` | off | Also write `coverage` again for the files of `epochs` that already have one. |

### Checking

| Option | Default | Meaning |
|---|---|---|
| `--verify [N]` | not run; `5` shards when given without a number | Compare the stored `coverage` with one built again from `epochs`, on N shards spread across the table. Writes nothing. |

### Large reads

RISE UP works out how much a command will read before it reads, and refuses a read above a limit
unless you allow it. On a research platform that monitors how much data is read, a very large
read should be a choice, never an accident. The dry run reads no data, so the limit never applies
to it.

| Option | Default | Meaning |
|---|---|---|
| `--byte-budget-gib GIB` | 3 GiB | Refuse to read more than this many GiB. |
| `--force-full-read` | off | Read whatever the size. |

## When it stops or refuses

**The read is over the limit.** With `--apply` or `--verify`, the command says how much it would
read and exits with 2, before reading. Do the work in several runs with `--shards` (`0-79`, then
`80-159`, and so on), raise `--byte-budget-gib`, or add `--force-full-read`.

**Another run is writing the folder, or a model run is reading it.** While it writes, the command
marks the folder as in use, so it never runs beside a build. If a build is running, `--apply`
refuses to start and exits with 4. It refuses in the same way while a model run (an experiment, an
application of a kept model, an embedding) is reading the folder, whose tables every model run
reads, and names that run's command: rewriting a table under a model would leave it reading part of
two builds. Run it again when the other has finished.

**It was stopped part-way.** Run it again: the files already written are kept, and the rest are
done.

A folder that does not exist is refused before anything is read, with one line naming it and an
exit code of 2, as every command that reads a dataset folder answers it:
`error: no such dataset folder: my-tables`.

Every other refusal is one line that starts with `REFUSED:` and says why, and nothing is written.

**The folder is not a dataset folder.** A folder with no `dataset_description.json` is refused
with an exit code of 1:

```text
REFUSED: my-tables has no dataset_description.json, so it is not a dataset folder: a dataset folder declares the format of its tables (TabularFileFormat) in that file.
```

**`--epoch-length-s` names an epoch length the folder does not hold.** The line names the ones it
holds, and the exit code is 2:

```text
REFUSED: the dataset folder holds no epochs at 60 s; it holds them at 3600 s. Leave --epoch-length-s out to derive every epoch length it holds.
```

**`epochs` lacks one of the three columns.** Refused before anything is read, in every mode, with
an exit code of 1. The line names the missing column.

**The `epochs` break a rule.** With `--apply`, a `timestamp` off the clock, a missing one, a
repeated row or a row with no participant is refused with the reason and an exit code of 1, and no
`coverage` is written for that file or the ones after it. In a table stored as shards, the shards before it keep the
`coverage` written for them; fix the shard that broke the rule, and run the command again to do
the rest. With a timestamp at half past the hour in an hourly table, the line reads:

```text
REFUSED: the epochs table at 3600 s breaks a rule of the canonical tables, so no coverage was written for the file that breaks it or the files after it: epochs: every timestamp must lie on the 3600 s epoch grid (a whole number of epochs after midnight); found 1 row(s) off it. The rows are deliberately not shown; the caller has the frame. Check the tables with python -m riseup.run.check_tables.
```

In a `csv` or `tsv` file, a `timestamp` that cannot be read as a time is refused in the same way:
one with a time zone, or a column that writes midnights as the date alone among times written in
full. [Your own tables](../../user-guide/devices/own-tables.md#from-other-software) says how to save
it.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Done, or nothing to do; a dry run or a `--verify` that found no difference. |
| 1 | Refused: the folder is not a dataset folder, `epochs` lacks one of the three columns or breaks a rule, or an `epochs` table is part-way through a rebuild. Also a `--verify` that found a difference or no `coverage` to compare. |
| 2 | Bad options, a `--data-root` that does not exist (`error: no such dataset folder: <folder>`), an `--epoch-length-s` the folder holds no epochs at, or a read over the limit. |
| 4 | Another run is writing this folder, or a model run is reading it. Only with `--apply`, the one mode that writes. |
| 6 | The computer ran out of memory while deriving. Close other programs, or work on fewer shards at a time with `--shards`. |
| 130 | Interrupted with Ctrl-C. Run it again: the files already written are kept, and the rest are done. |
| 143 | Stopped by a termination signal, such as the dashboard's Stop button. Run it again, as after 130. |

Code 3, with which the commands that build tables answer tables that already exist, never arises
here: a `coverage` that is already there is left alone, and the command exits with 0.
