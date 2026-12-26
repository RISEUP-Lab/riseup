# `python -m riseup.run.demo`

Make a demo dataset: a complete [*dataset folder*](../../user-guide/tables/dataset-folder.md) (the
folder that holds one study's files and tables) of invented people and invented data, written on
your own computer, for learning RISE UP without data of your own. There are three kinds. The
`sessions` kind holds the raw files of an [Empatica E4](../../user-guide/devices/e4.md), a
research-grade wristband, to practise processing. The `episodic` and `longitudinal` kinds hold
[*canonical tables*](../../user-guide/tables/canonical-tables.md) already made, the tables that
every later step of RISE UP reads, to practise everything after processing. The command writes into
a new or an empty folder only, so it can never overwrite a file of yours.
[Getting started](../../getting-started.md) introduces the three kinds and what each is for.

```bash
python -m riseup.run.demo --data-root <folder> --kind <kind> [options]
```

## An example

These three commands make the small demo datasets, four people each, that every example on this
site uses:

```bash
python -m riseup.run.demo --data-root riseup-demo-episodic --kind episodic --participants 4
python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4
python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
```

Each takes a few seconds. The command first says what it is about to make, with an estimate of its
size and of the time it will take, then makes it, then says what it made. This is the
`longitudinal` one:

```text
demo dataset : longitudinal
folder       : riseup-demo-longitudinal
seed         : 0
participants : 4 people, 24 sessions in the participants file
size         : about 0.2 MiB in 8 files (an estimate)
time to make : about 5 s on a recent laptop (an estimate)

making the demo dataset ...
Demo people: 100%|██████████| 4/4 …

wrote        : riseup-demo-longitudinal
participants : 4 people, 24 sessions in the participants file; 8 files, 0.2 MiB
episodes     : 1 participant(s) have an episode during the recording
data problem : no hr sensor: demo-001, demo-004
data problem : low adherence: demo-003
data problem : lost device: nobody
data problem : early dropout: nobody

next:
  check it: python -m riseup.run.check_tables --data-root riseup-demo-longitudinal
  explore and model it: start the dashboard (riseup-dashboard) and open riseup-demo-longitudinal on the Dataset tab
```

The sessions are the rows of the participants file: here six for each person, one for each
four-week stretch of the 24-week recording. Sizes are printed in MiB or GiB (1 MiB is about
1.05 MB). The `episodes` line counts the people who have an episode of the invented illness, and
each `data problem` line names the people given one of the problems planted on purpose, which
[What the datasets hold](#what-the-datasets-hold) describes; with only four people, there is nobody
left for two of them. The command exits with 0.

The lines under `next` say what to do with the dataset, and differ by kind. For the `sessions`
kind they are the commands that process it, each with an estimate of its time:

```text
next:
  process it, movement only (about 10 s on a recent laptop): python -m riseup.run.e4 --data-root riseup-demo-sessions --sensors accelerometer
  or with every sensor, skin conductance and pulse too (about 6 min; needs riseup[e4]): python -m riseup.run.e4 --data-root riseup-demo-sessions
  or in the dashboard: open the folder on the Dataset tab, then Preprocess (Empatica E4).
```

The commands are spelled for your computer: they begin with `python` when that is the Python
RISE UP is installed in, and with that Python's full path otherwise. The first of them is the one
this site's examples run, described on the [`python -m riseup.run.e4` page](e4.md).

Without `--participants`, a kind is made at its full size. Add `--dry-run` to see what that is
before anything is written:

```bash
python -m riseup.run.demo --data-root my-demo --kind sessions --dry-run
```

```text
demo dataset : sessions
folder       : my-demo
seed         : 0
participants : 8 people, 8 sessions in the participants file
size         : about 843.0 MiB in 35 files (an estimate)
time to make : about 15 s on a recent laptop (an estimate)

DRY RUN: nothing made. Run again without --dry-run to make it.
```

A dry run makes the same checks as a real one, the room on the disk included, and writes nothing,
not even the folder.

## The folder it writes into

A demo dataset includes the files that a study's owner normally supplies (the description of the
dataset and the participants file), so the command must never run where such files could already
exist. It therefore writes only into a folder that does not exist yet, which it creates, or into an
empty one. A folder holding only the files an operating system leaves by itself (`.DS_Store`,
`Thumbs.db`, `desktop.ini`) counts as empty. There is no option to overwrite: to make a demo
again, delete its folder, or name another.

The folder is on your own computer: a location in cloud storage (`gs://…`) is refused. A `~` at
the start of `--data-root` stands for your home folder. Before making anything, the command also
checks that the disk has room: the demo's estimated size and a quarter more, with 1 GiB left free
afterwards.

## What it writes

| Kind | Files, under the dataset folder | What they are |
|---|---|---|
| every kind | `dataset_description.json`, `participants.tsv`, `participants.json` | the dataset's description, the participants file, and what each of its columns means |
| `sessions` | `sourcedata/<participant>/ses-01/wearable/acc.csv`, `bvp.csv`, `eda.csv`, `temp.csv` | each person's E4 session, as the device's own files |
| `episodic` | `wearables/epochs/epoch_60s.parquet` and `epoch_3600s.parquet`, `wearables/coverage/coverage_60s.parquet` and `coverage_3600s.parquet`, `wearables/intervals.parquet`, `wearables/daily.parquet`, `wearables/_BUILD.json` | the canonical tables, with `epochs` by the minute and by the hour, and the [build record](../../user-guide/tables/canonical-tables.md#the-build-record), which says how they were made |
| `longitudinal` | `wearables/epochs/epoch_3600s.parquet`, `wearables/coverage/coverage_3600s.parquet`, `wearables/intervals.parquet`, `wearables/daily.parquet`, `wearables/_BUILD.json` | the canonical tables, with `epochs` by the hour, and the build record, which says how they were made |

The description records, under `RISEUPDemo`, the kind, the seed and the number of people: that is
how the command recognises a demo it has already made. It also states the data's licence, CC BY
4.0, and how to acknowledge them.

At its full size each kind is small enough for a laptop. These sizes are what the command wrote,
and these times what it took, on an Apple M4 Pro:

| Kind | People, by default | People, at most | Files | On disk | Time to make |
|---|---|---|---|---|---|
| `sessions` | 8 | 40 | 35 | 843.2 MiB | 14 s |
| `episodic` | 80 | 160 | 10 | 14.8 MiB | 9 s |
| `longitudinal` | 120 | 480 | 8 | 2.6 MiB | 11 s |

Making any of them took about 1 GB of memory. The ceilings keep a demo within a laptop's memory
and disk: the largest `episodic` and `longitudinal` demos each took under 2 GB of memory to make,
and the largest `sessions` demo is estimated at 4.12 GiB on disk.

### What the datasets hold

The three kinds are made by one model of an invented cohort, so they tell the same story. Half the
people are in the group `control` and half in the group `case`, and, independently, half are
`less_active` and half `more_active` in the column `lifestyle`. A quarter of the people are in each
of the four combinations, which is why `--participants` must be a multiple of 4. The participants
file gives each person's group, `lifestyle`, sex and age, and a `symptom_score` from 0 to 27 for
each session.

Every difference is planted, and none has clinical meaning. A case is less active than a control,
has a flatter daily pattern of activity and a higher resting heart rate, sleeps later and less
regularly, spends more of the night awake, and has a higher symptom score. Total sleep time is left
equal on purpose, as a difference that an analysis should not find. A case may also be in an
*episode*, a stretch of three to five months during which those differences deepen, the symptom
score rises further, and the daily swing of skin temperature and the level of skin conductance
fall. The
two levels of `lifestyle` differ in the usual number of steps a day and in nothing else: they are
there for a clustering, an analysis that looks for groups without being told of any, to find.

Two everyday patterns are planted as well, in everyone: past the age of 40, the usual number of
steps falls with age, and at the weekend people walk less and sleep later. These are the only
dependencies planted, so nothing else in the data can be read as a finding. The two kinds that hold
tables record the size of every planted effect in their build record, `wearables/_BUILD.json`, under
`settings`, as `effects`.

The kinds differ in who has an episode and in what goes wrong with the data:

| Kind | Episodes | What is missing |
|---|---|---|
| `sessions` | none with a beginning or an end: each case is given one depth of illness, held through the session | one stretch of about three hours off the wrist, on the afternoon of the session's one complete day |
| `episodic` | every case has one, which may begin before the first visit or after the last, so about four in ten of the cases' visits fall in one; `mood_state` says which | the same stretch off the wrist in every session; one control and one case miss their last visit (`missed visit`) |
| `longitudinal` | half the cases have one, never before the ninth week, so the first two visits are never in one; `mood_state` says whether a visit falls in one | the gaps of everyday wear, and four planted problems, below |

In the `episodic` kind every case has an episode, so a difference between cases and controls there
mixes what a case always has with what an episode adds; in the `longitudinal` kind the half of the
cases with no episode keeps the two apart. The `episodic` tables have the form of the tables that
[`python -m riseup.run.e4`](e4.md) writes, but their values are written straight from the invented
cohort, not computed from a raw signal.

In the `longitudinal` kind everyone, case or control alike, charges the wristband of an evening
every four to six days, takes it off for a shower most mornings, and now and then leaves it off
for a night. Four further problems are each given to one control and one case, so that a problem
never comes with a group:

| Printed as | What is planted |
|---|---|
| `no hr sensor` | a wristband with no heart-rate sensor: the heart-rate column, `hr_avg`, is empty, so whether the wristband was worn is unknown, `wear_flag` is missing, and none of the person's days counts as a valid day |
| `low adherence` | the wristband is left off for whole days, about three days in ten |
| `lost device` | no data at all for three weeks, in the second half of the recording |
| `early dropout` | the recording stops after ten weeks, and the participants file has no row for the sessions the person did not finish |

## Options

### What to make

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The folder to write: one that does not exist yet (it is created) or an empty one, on this computer. |
| `--kind NAME` | required | Which demo: `sessions`, `episodic` or `longitudinal`. |
| `--participants N` | the kind's full size: 8, 80 or 120 | How many invented people: a positive multiple of 4, at most 40 for `sessions`, 160 for `episodic` and 480 for `longitudinal`. |
| `--seed N` | `0` | The random seed, 0 or more. The same kind, number of people and seed give the same data; another seed draws other invented people. It is recorded in the dataset's description. |

### Running

| Option | Default | Meaning |
|---|---|---|
| `--dry-run` | off | Check the folder and the disk, say what would be made, with an estimate of its size and time, and make nothing. |

## When it refuses or stops

The command refuses before it writes anything, and says why. Most refusals are about the folder:

| What the folder holds | What the command does | What to do |
|---|---|---|
| the same demo: this kind, seed and number of people | says `already complete`, does nothing, and exits with 3; a `sessions` demo that has since been processed still counts | nothing; to make it again, delete the folder first |
| another demo: a different kind, seed or number of people | refuses, naming both, and exits with 1 | name another folder, or delete this one |
| a demo whose making was interrupted | refuses, and exits with 1 | delete the folder and run again |
| anything else: files of your own, or the path is a file | refuses, and exits with 1 | name a new folder, which is created, or an empty one |

Delete only a folder that this command made. Where a folder holds anything else, the command never
asks you to delete it, only to name another. These are the first two messages, as printed when the
small `longitudinal` demo is asked for a second time, and then at its full size:

```text
already complete: riseup-demo-longitudinal holds the longitudinal demo dataset with seed 0 and 4 participants. Nothing to do; to make it again, delete the folder.
```

```text
REFUSED: riseup-demo-longitudinal holds a different demo dataset (kind 'longitudinal', seed 0, 4 participants; asked for kind 'longitudinal', seed 0, 120 participants). Delete the folder, or name another one.
```

A run that is stopped, by Ctrl-C, by the dashboard's Stop button or by a termination signal (the
computer shutting down, for one), says so in one line and exits with 130 (Ctrl-C) or 143 (the
others):

```text
Stopped: interrupted (Ctrl-C). If it had begun to write, the folder is marked unfinished: delete the folder and run the same command again.
```

Stopped while it is writing, it leaves its folder holding a file named `_DEMO_UNFINISHED`, and
that is what marks the demo as interrupted from then on. Nothing in such a folder is worth keeping:
delete it and make the demo again. A run stopped earlier, before it has begun to write, leaves
nothing, not even the folder, and the same command can simply be run again.

The other refusals are about the computer and the options:

- **Too little room on the disk.** The command says how much is free and how much the demo needs,
  and exits with 1. Free some space, name a folder on another disk, or make a smaller demo with
  `--participants`.
- **Another run is writing the folder.** A second command on a folder that a first is still
  filling says `REFUSING TO START`, names the run that holds the folder, and exits with 4. Wait
  for the first to finish.
- **An option it cannot accept.** A missing `--data-root` or `--kind`, a number of people that is
  not a positive multiple of 4 or is above the kind's ceiling, a negative seed, or a location in
  cloud storage: the command prints its usage line and the reason, and exits with 2.

If the computer runs out of memory, the command stops, exits with 6 and says what to do: delete
the folder if it had begun to write, then close other programs and run it again, make a smaller
demo with `--participants`, or make it on a computer with more memory.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | The demo dataset was written, or a dry run finished. |
| 1 | Refused: the folder holds something else, or the disk has too little room. |
| 2 | Bad options. |
| 3 | This demo is already in the folder; nothing was done. |
| 4 | Another run is writing this folder. |
| 6 | The computer ran out of memory. Delete the folder if it had begun to write, then run again, with fewer `--participants` or other programs closed. |
| 130 | Interrupted with Ctrl-C. Delete the folder if it had begun to write, then run the same command again. |
| 143 | Stopped by the dashboard's Stop button or a termination signal. Delete the folder if it had begun to write, then run the same command again. |
