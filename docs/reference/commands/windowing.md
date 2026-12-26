# `python -m riseup.run.windowing`

Compute the features of a [dataset folder](../../user-guide/tables/dataset-folder.md): for each
participant, cut the recording in its `epochs` table into windows of whole days, summarise one
signal in each window, and save the results as a *feature set* under `features/`. An *epoch* is
the fixed slice of time, an hour, say, that one row of the
[`epochs` table](../../user-guide/tables/canonical-tables.md#the-epochs-table) summarises, and a
*session* is one deployment of a device on a participant. [Features](../../user-guide/features.md)
explains how the windows are cut, how each window's quality is judged and how to choose the
settings; [Circadian and descriptive features](../../user-guide/features/circadian-and-descriptive.md)
gives each measure's method and every column of the two tables the command writes.

```bash
python -m riseup.run.windowing --data-root <folder> --signal-column <column> --max-gap-days <days> --descriptive-gate <gate> --hourly-wear-rule <rule> --max-signal-value <ceiling> --cosinor-transform <transform> [options]
```

The six settings after the folder have no default, because each changes what the features mean
and the right value depends on the study: without any one of them the command stops at once, names
the ones missing, and exits with 2. Every other option has a default.

## An example

The study demo holds 20 invented people who wear a wristband for up to 24 weeks, with their steps
and pulse rate in hourly rows. This makes it and computes its features, for both signals in one run:

```bash
python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
python -m riseup.run.windowing --data-root riseup-demo-study --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
```

The second command prints its plan, shows a progress bar while it works, and ends with what it
wrote:

```text
dataset folder   : riseup-demo-study
configuration    : E3600_L7_S1_steps
                 : E3600_L7_S1_hr_avg
max_gap_days     : 1   (respect_sessions=True)
deployment regime: continuous
participants     : 20 of 20 in the tables
batches          : 1 of 25 (1 pending)
epochs to read   : ~0.3 MiB on disk (0.3 MiB whole table, 100.0% of it)

wrote            : riseup-demo-study/features/E3600_L7_S1_steps
windows          : 2,420 (1,749 passing QC)
complete         : True

wrote            : riseup-demo-study/features/E3600_L7_S1_hr_avg
windows          : 2,420 (1,739 passing QC)
complete         : True
```

Each `configuration` line names a feature set the command will write, one for each signal:
`E3600_L7_S1_steps` holds the features of `steps`, from epochs of 3,600 seconds, in 7-day windows
stepped by 1 day. The next lines repeat the gap the windows may bridge and whether they stay
inside sessions, and the `DeploymentRegime` the folder's description declares (`undeclared` when
it declares none). `batches` says how the participants are divided: here one batch of up to 25
people, still to compute. `epochs to read` is how much of the `epochs` table the command will
read, worked out before it reads anything. Once the work is done, each feature set is reported
with its number of windows, how many of them pass the quality checks, and whether the set is
complete. The run takes about five seconds on an Apple M4 Pro.

A copy of the folder is a safe place to try the command:

```python
>>> import json
>>> import shutil
>>> from pathlib import Path
>>> from riseup.preprocessing import read_feature_tables
>>> _ = shutil.copytree("riseup-demo-study", "my-windowing", dirs_exist_ok=True)
>>> folder = Path("my-windowing/features/E3600_L7_S1_hr_avg")
>>> sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())
['_COMPLETE', 'config.json', 'index.parquet', 'window_qc/shard_00000.parquet', 'windowed_features/shard_00000.parquet']
>>> config = json.loads((folder / "config.json").read_text())
>>> {key: config[key] for key in ["signal_column", "max_gap_days", "hourly_wear_rule", "cosinor_transform"]}
{'signal_column': 'hr_avg', 'max_gap_days': 1, 'hourly_wear_rule': 'flag', 'cosinor_transform': 'raw'}
>>> quality = read_feature_tables("my-windowing", "E3600_L7_S1_hr_avg")["window_qc"]
>>> print(quality.loc[~quality["qc_pass"], "qc_fail_reasons"].value_counts().to_string())
qc_fail_reasons
INSUFFICIENT_VALID_DAYS                              417
INSUFFICIENT_VALID_DAYS,INSUFFICIENT_PROFILE_BINS    264
```

Of the 681 windows of pulse rate that fail, the 264 that fail both checks belong to the two people
whose band has no pulse sensor. Running the same command on the copy finds both feature sets
complete, refuses, and exits with 3:

```bash
python -m riseup.run.windowing --data-root my-windowing --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
```

```text
dataset folder   : my-windowing
configuration    : E3600_L7_S1_steps
                 : E3600_L7_S1_hr_avg
max_gap_days     : 1   (respect_sessions=True)
deployment regime: continuous

error: my-windowing/features/E3600_L7_S1_steps is already complete.
       my-windowing/features/E3600_L7_S1_hr_avg is already complete.
       Pass --overwrite to rebuild, or drop the configuration from the command.
```

A dry run plans a command and stops before reading any epoch or writing anything. Asked for weekly
windows and for 28-day windows stepped by 7 days, it says which of the two feature sets is
already there:

```bash
python -m riseup.run.windowing --data-root my-windowing --signal-column steps --window-length 7,28 --window-step-size 1,7 --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule flag_or_signal --max-signal-value none --cosinor-transform log1p --dry-run
```

```text
dataset folder   : my-windowing
configuration    : E3600_L7_S1_steps
                 : E3600_L28_S7_steps
…
--dry-run: nothing read, nothing written.
would write      : my-windowing/features/E3600_L7_S1_steps  (complete; a real run is refused without --overwrite)
would write      : my-windowing/features/E3600_L28_S7_steps
```

## What the folder must hold

A `dataset_description.json` that declares `TabularFileFormat`, and the `epochs` table at the
resolution asked for (`--epoch-length-s`, an hour by default), holding the column of each signal
named. Of `epochs` the command reads six columns and the column of each signal: `participant_id`,
`session_id`, `timestamp`, `epoch_length_s`, `source` and `wear_flag`. It reads no other table.
With `--split`, it also reads the split's file under `splits/`.

```text
my-windowing/
├── dataset_description.json             declares TabularFileFormat; DeploymentRegime is read
├── splits/
│   └── by_group_5folds.parquet          read with --split by_group_5folds
├── wearables/
│   └── epochs/
│       └── epoch_3600s.parquet          read: six columns and each signal's
└── features/
    └── E3600_L7_S1_steps/               written by this command
```

An `epochs` table left unfinished by a build of the canonical tables that stopped is refused, the
dry run included: the command says which build did not finish and how to finish it, and exits
with 1, or with 4 while that build is still running.

## Which participants and windows are computed

By default the command computes every participant in the `epochs` table, in batches of 25 in
order of their ids (`--batch-size` sets the number), and writes each batch as a part of the feature
set as soon as it is done. The parts are numbered, the feature set keeps the list of the
participants in each, and it is marked complete once every part is saved.
`--limit N` computes only the first N participants, for a quick trial. `--split NAME` with
`--split-set SET` computes only the participants of one set of a frozen split, and adds the split
and the set to the feature set's name: `--split by_group_5folds --split-set pretrain_held_out`
writes `E3600_L7_S1_steps__by_group_5folds-pretrain_held_out`, beside the feature set of the whole
dataset. [`python -m riseup.run.split`](split.md) makes the split.

Each signal is computed at each window, every signal at every window in a feature set of its own.
`--window-length` and `--window-step-size` each take a comma list: the steps pair with the lengths
in order, or a single step serves every length. The `epochs` table is read once for all of them.

Before reading anything, the command checks every combination of signal and window against the
rules the features follow, refuses the run at the first one broken, and exits with 2. Among the
combinations refused this way are a window length outside 1 to 28 days, a step longer than the
window, `flag_or_signal` on any column but `steps`, a cosinor transform the column's unit does not
admit, the column `mad`, fewer than 5 valid days asked for, a worn share of an hour outside 0 to 1,
and a time zone that does not exist.
For example, `--hourly-wear-rule flag_or_signal` with `--signal-column hr_avg` stops with:

```text
error: --signal-column hr_avg at --window-length 7 --window-step-size 1: hourly_wear_rule='flag_or_signal' is refused on signal_column 'hr_avg': the rule reads `signal > 0` as 'the wrist moved', which holds for a count and not for a continuous channel, so on 'hr_avg' it would flip every measured non-wear hour to worn. Permitted columns: ['steps'] (windowing/classical.COUNT_LIKE_SIGNALS). Use hourly_wear_rule='flag'.
```

A column that the folder's description lists under `UnusableColumns` is computed like any other.
A model asked to read the feature set refuses it, quoting the description's reason.

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `features/<set>/windowed_features/` | the feature table: one row per window, one part for each batch |
| `features/<set>/window_qc/` | the window quality table: one row per window |
| `features/<set>/config.json` | the configuration the feature set records: the settings it was computed with, the time zone, the folder's `DeploymentRegime`, the build of the canonical tables it was computed from, and the version of RISE UP that computed it (`riseup_version`) |
| `features/<set>/index.<format>` | which participants each part holds |
| `features/<set>/_COMPLETE` | written once every batch has its part saved |

The tables are in the folder's own file format, its `TabularFileFormat`, and
[`riseup.preprocessing.read_feature_tables`](../api/read_feature_tables.md) reads them;
[`riseup.preprocessing.list_feature_sets`](../api/list_feature_sets.md) lists the sets. A feature
set without `_COMPLETE` is one whose run has not finished, and reading it gives a warning that
participants may be missing. While it runs, the command also keeps a
marker in the dataset folder saying that the folder is in use, and removes it when it ends.

The feature set's name holds the epoch length, the window's length and step, and the signal:
`E<seconds>_L<days>_S<days>_<signal>`. The other settings are in `config.json`. A command that
names an existing feature set under a different gap, gate, wear rule, ceiling, transform, quality
threshold, session rule or time zone is refused, and so is one run after the folder's
`DeploymentRegime` has changed: run it with `--overwrite` to compute the feature set again under
the new settings. A feature set written before RISE UP recorded the time zone and the
`DeploymentRegime` is not compared on those two. The build of the canonical tables is checked on
its own: an unfinished feature set computed from an earlier build is refused, and one whose build
is not known is resumed.

## Options

### The six settings with no default

[Features](../../user-guide/features.md#the-six-settings-with-no-default) explains each of these
and how to choose it. The last three depend on the signal, and take one value for every signal or
one for each signal, as in `steps=log1p,hr_avg=raw`.

| Option | Default | Meaning |
|---|---|---|
| `--signal-column COLUMN` | required | The epoch column to summarise (`steps`, `hr_avg`, `enmo`, …), or a comma list of several (`steps,hr_avg`), each written to its own feature set. |
| `--max-gap-days DAYS` | required | The longest run of missing days a window may bridge: a whole number, 0 or more. A window that would span a wider gap is not made. |
| `--descriptive-gate GATE` | required | Which epochs enter the mean, the standard deviation and the coefficient of variation: `worn`, only epochs known to be worn, or `observed`, every epoch holding a value that is not known to be non-wear, which on a count includes hours recorded as zero while off the wrist. |
| `--hourly-wear-rule RULE` | required | How an hour's wear is judged for the circadian features: `flag`, the wear flag as given, or `flag_or_signal`, which also counts an epoch with a positive reading as worn, and is allowed only on `steps`. |
| `--max-signal-value VALUE` | required | A ceiling above which a value is set to missing as a failed measurement, or `none`. |
| `--cosinor-transform TRANSFORM` | required | The transform applied before the cosinor fit, and only there: `log1p` (only on `steps`), `log_mg_plus_1` (only on `enmo`) or `raw`, none, on any column. |

### The folder and the windows

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder: a local path or a `gs://` address. |
| `--epoch-length-s S` | `3600` | Which `epochs` table to read, by its epoch length in seconds. It is part of the feature set's name. |
| `--window-length DAYS` | `7` | The window's length in whole days, from 1 to 28, or a comma list (`7,28`), one feature set for each. |
| `--window-step-size DAYS` | `1` | How many days apart windows start, from 1 to the window's length: one step for every length, or a comma list paired with `--window-length` in order. |
| `--no-respect-sessions` | off | Let a window run from one session into the next. Refused in a folder whose description declares `DeploymentRegime` `episodic`. |
| `--timezone ZONE` | no check of the clocks | The recordings' time zone, such as `Europe/London`. With it, a window holding a change of the clocks to or from daylight saving time fails the quality checks (`DST_TRANSITION`) but keeps its values; without it, the check is not run. |

### Quality thresholds

These decide which windows get circadian features. Each window's row in the quality table records
the values it was judged by, and
[Circadian and descriptive features](../../user-guide/features/circadian-and-descriptive.md)
explains each.

| Option | Default | Meaning |
|---|---|---|
| `--min-wear-fraction-per-hour F` | `0.5` | The share, from 0 to 1, of an hour's epochs whose wear is known that must be worn for the hour to hold a value. |
| `--min-valid-hours-per-day H` | `16` | The hours of wear a day needs to be valid: a whole number from 1 to 24. |
| `--min-valid-days-per-window D` | `7` | The valid days a window needs for its circadian features: 5 or more. |
| `--min-populated-profile-bins N` | `16` | How many of the 24 hours of the window's average day must hold a value: from 1 to 24. |

### Who is computed

| Option | Default | Meaning |
|---|---|---|
| `--split NAME` | the whole dataset | With `--split-set`, compute only one set of the frozen split `splits/NAME.parquet`. |
| `--split-set SET` | needed with `--split` | Which set: `pretrain_fit`, `pretrain_select` or `pretrain_held_out`, the three sets of people a split holds for pre-training a model. |
| `--limit N` | every participant | Compute only the first N participants, in order of their ids. The feature set this writes is complete with those participants alone, and a later run without `--limit` finds it complete: try it on a copy of the folder, or compute the set again with `--overwrite`. |

### Running in parts

| Option | Default | Meaning |
|---|---|---|
| `--batch-size N` | 25 participants | How many participants each batch, and so each part of the feature set, holds. Keep it the same for every run of one feature set: a run that would continue an unfinished set with other batches is refused. Refused with `--split`, which makes one batch for each shard of the `epochs` table: each of the files a large table is stored in, holding some of its participants. |
| `--shards RANGE` | every batch | Compute only these batches, by number: `0-79`, or `0-9,20`. Later runs with the same `--batch-size` compute the rest, and the run that finds every batch saved marks the feature set complete. Refused with `--overwrite`. |
| `--overwrite` | off | Delete the feature sets the command names and compute them again from the start. |
| `--dry-run` | off | Print the plan and stop, before reading any epoch or writing anything. |

### Large reads

RISE UP works out how much a command will read before it reads, and refuses a read above a limit
unless you allow it. On a research platform that monitors how much data is read, a very large
read should be a choice, never an accident.

| Option | Default | Meaning |
|---|---|---|
| `--byte-budget-gib GIB` | 3 GiB | Refuse to read more than this many GiB. |
| `--force-full-read` | off | Read whatever the size. |

## When it stops or refuses

**A feature set is already complete.** When every feature set the command names is complete, with
the settings the command gives, it says so and exits with 3; when only some are, it refuses and
exits with 1, rather than write the others alone. Drop the finished set from the command, or add
`--overwrite` to compute it again.

**A feature set was computed with other settings.** Two commands can name the same feature set and
differ in a setting its name does not hold. One feature set never holds windows computed under two
settings, so the second command is refused with an exit code of 1, whether the set is complete or
not, before any epoch is read, the dry run included. The message has a line for each setting that
differs. Asked for the feature set above again with `--max-gap-days 3` and a time zone, the command
says:

```text
error: the feature set my-windowing/features/E3600_L7_S1_steps was computed with other settings, and one feature set never holds windows computed under two:
  - --max-gap-days: started with 1, now 3
  - --timezone: started with none, now Europe/London
Nothing was computed. Give the command the settings the feature set was started with, or pass --overwrite to compute it again with these.
```

Two settings are not options of the command: the folder's `DeploymentRegime`, and the way RISE UP
computes the circadian features, which a new version can correct. Where one of those differs, only
`--overwrite` computes the set again.

**It was stopped part-way.** Ctrl-C, the dashboard's Stop button or a computer out of memory stop
the run, and the batches already written are kept. Run the same command again, and it computes only
the batches still missing.

The run that continues must keep the batch size (`--batch-size`) and the participants. A batch
already written is recognised by its number, so with another batch size, or with other participants
(`--limit`, or people added to the `epochs` table or taken out of it), a number could stand for
other people, and the feature set could be marked complete without some of them. Such a run is
refused before any epoch is read, the dry run included, with an exit code of 1. The message names
each difference: the batch size the set was started with and the one planned now, and how many
participants were added and removed. Run the command with the values the set was started with, or
compute the set again with `--overwrite`.

An unfinished feature set computed from an earlier build of the canonical
tables, or over a split that has since been frozen again with other people, is refused before any
epoch is read, with a message that says so, and an exit code of 1: resuming would mix windows
from both. `--overwrite` computes it again from the current tables or split.

**A participant could not be computed.** The command lists the participants whose features could
not be computed (the first 20), each with the reason, leaves their batch unwritten and the feature
set incomplete, and exits with 1. Every other batch is written.

**The read is over the limit.** The command says how much it would read and exits with 2 before
reading. Where the same work can be done in parts that each fit the limit, it gives the `--shards`
of each part: run them one after the other. It gives none with `--overwrite`, which takes no
`--shards`, or where one batch alone is over the limit. Otherwise raise `--byte-budget-gib`, or add
`--force-full-read`.

**Another run is writing the folder, or a model run is reading the feature set.** While it writes,
the command marks the folder as in use, so two runs never write it at once. A second run refuses to
start and exits with 4. So does a run started while a model run (an experiment, an application of a
kept model, an embedding) is reading a feature set this run would write; the refusal names the
feature set and that run's command. A feature set of another configuration is computed while a
model run reads the first.

**The folder declares an episodic study and the command has `--no-respect-sessions`.** Refused
with an exit code of 2. In an episodic study each device is issued for a set wear period and
returned, so between two sessions it was at the study centre, not on the participant, and no window
may join them.

**The split cannot be read, or holds no such set.** Refused with one line naming the problem, and
an exit code of 2.

**The folder does not exist.** A mistyped path is refused before anything is read or printed, with
one line naming it and an exit code of 2, as every command that reads a dataset folder answers it:
`error: no such dataset folder: my-folder`.

**The folder has no `dataset_description.json`, or it declares no `TabularFileFormat`.** Refused
before the settings are printed, with one line beginning `REFUSED:` that names the file, and an
exit code of 2, as `riseup.run.split` refuses it.

**The folder holds no `epochs` table at the epoch length asked for.** Refused before the settings
are printed, with one line naming the lengths the folder does hold, and an exit code of 2:
`error: --epoch-length-s: the dataset folder my-folder holds no epochs table at 60 s; its epochs
tables are at 3600 s`. Ask for one of those lengths. Where the folder's last build is unfinished,
that build may still write the length, and the command refuses instead with the unfinished build's
words, after the settings.

**A signal is not a column of the `epochs` table, or holds no numbers.** A name that is not one of
the table's columns (a misspelt `stepz`, say) is refused before anything is read, with one line that
lists the table's columns, and an exit code of 2. So is a column that holds no numbers, such as
`source`, `timestamp` or `wear_flag`, since a window's mean, sd and cv need them.

**No window passes the quality checks.** Not an error: the feature set is written and complete, and
a note says so. At a window shorter than the valid days needed, it is what to expect, and
`qc_fail_reasons` says `CIRCADIAN_NOT_APPLICABLE` on every row.

## Exit codes

| Code | Means |
|---|---|
| 0 | The run finished without a failure, or the dry run finished. Each feature set's line `complete` says `True` or `False`: a set is incomplete when `--shards` named only some batches. |
| 1 | Refused or failed: a feature set named was computed with other settings, some of the feature sets named are complete already, a participant could not be computed, the `epochs` table is unfinished, an unfinished feature set was started with another batch size or other participants, was computed from an earlier build of the tables or over a split since frozen again, or a Python error. |
| 2 | Bad options or settings: a setting missing or broken, a combination refused, a dataset folder that does not exist (`error: no such dataset folder: <folder>`) or has no usable `dataset_description.json`, no `epochs` table at the epoch length asked for, a signal that is not a column of the `epochs` table or holds no numbers, the split unreadable, or the read over the limit. No epoch was read. |
| 3 | Every feature set named is complete already, with the same settings. Nothing was done. |
| 4 | Another run is writing the dataset folder, or a model run is reading the feature set. |
| 6 | The computer ran out of memory. The batches already written are kept: run the same command again. |
| 130 | Interrupted with Ctrl-C. The batches already written are kept. |
| 143 | Stopped by a termination signal, such as the dashboard's Stop button. The batches already written are kept. |
