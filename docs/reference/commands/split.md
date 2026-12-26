# `python -m riseup.run.split`

Write a *split* into a [dataset folder](../../user-guide/tables/dataset-folder.md): which
participants an analysis fits its models on, which it uses to choose between them, and which it
finally evaluates on. The command draws a split from the participants of the folder's
[canonical tables](../../user-guide/tables/canonical-tables.md), or takes one your study drew, and
*freezes* it under a name, so that every analysis that uses the name uses the same people.

A model judged on the people it was fitted on, or on the people used to choose it, looks better
than it is. A split keeps these roles apart by person, so that no one's recordings are in two of
them. Freezing makes the split a fixed record: RISE UP writes a fingerprint of who is in which
set beside it, refuses a split file that no longer matches its fingerprint, and replaces a frozen
split only when you ask it to, so an analysis can always say exactly which people it used.

A split is drawn in three steps, each with words of its own:

- **Pre-training.** A study that pre-trains a model on its own recordings also records who that
  model is pre-trained on and who is held out from pre-training, so that the question that follows
  is studied only on people the model has never seen. Each participant is put in one of three
  sets: `pretrain_fit`, `pretrain_select` or `pretrain_held_out`. By default everyone is held out,
  since most studies pre-train nothing.
- **Folds.** The people held out from pre-training can be dealt into *K* *folds*, groups of about
  equal size (`task_fold`, numbered from 0). An analysis can then cross-validate: fit on some folds
  and score on another, round by round. The output also calls a fold a *part*.
- **Task sets.** Each person held out from pre-training can be given a *task set*: the training
  set (`task_fit`), the model-selection set (`task_select`, called the validation set in machine
  learning) or the evaluation set (`task_evaluate`, the test set). Task sets are made from whole
  folds, or drawn from fractions of the people.

[Splits](../../user-guide/tables/outcome-tables.md#splits), on the outcome tables card, explains
the split file's columns, how it is drawn and its record, and
[Experiment protocols](../../user-guide/models/protocols.md) how an experiment uses its sets and
folds.

```bash
python -m riseup.run.split --data-root <folder> --name <name> --n-folds <K> [options]
python -m riseup.run.split --data-root <folder> --name <name> --fractions fit=<a>,select=<b>,evaluate=<c> [options]
python -m riseup.run.split --data-root <folder> --name <name> --from-file <file> [options]
python -m riseup.run.split --data-root <folder> --name <name> --add-subsets [<mapping>]
```

```mermaid
flowchart LR
    P["Every participant<br/>of the canonical tables"] --> F["pretrain_fit"]
    P --> S["pretrain_select"]
    P --> H["pretrain_held_out"]
    H --> K["Folds 0 to K−1"]
    K --> T["Task sets: task_fit,<br/>task_select, task_evaluate"]
    H -. "or drawn from fractions" .-> T
```

The diagram shows the order in which a split is drawn. Only the people held out from pre-training
reach the folds and the task sets, which are made from whole folds or, by the dotted path, drawn
straight from fractions of those people.

In the dashboard, the **Split** step of the Study design tab writes splits with this command. It
runs the command with `--dry-run` first and shows the number of people in each fold and set, how
evenly they are balanced and any warning, before anything is written.

## An example

The study demo, `riseup-demo-study`, is the `longitudinal` [demo dataset](demo.md) made for
twenty invented people, half in the group `case` and half in the group `control`. Its label file
`labels/group.parquet` says which person is in which group;
[`python -m riseup.run.labels`](labels.md) wrote it. The last of these commands, which make the
study demo, draws a split of five folds balanced on that label file:

```bash
python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
python -m riseup.run.labels --data-root riseup-demo-study --labelling group --column group --mode session
python -m riseup.run.split --data-root riseup-demo-study --name by_group_5folds --n-folds 5 --stratify-labelling group
```

The split prints:

```text
dataset folder : riseup-demo-study
participants   : 20
draw           : seed 0 (default), held-out fraction 1 (default), pre-training selection fraction 0 (default)
  pretrain_fit     : 0
  pretrain_select  : 0
  pretrain_held_out: 20
outer folds    : 5 over the held-out participants, dealt (default) (fold 0: 4, fold 1: 4, fold 2: 4, fold 3: 4, fold 4: 4)
task sets      : fit=2-4,select=1,evaluate=0 (the default mapping) (default)
balancing      : labels/group.parquet, label_source_version sha256:167f9…
balance on labels/group.parquet (held-out participants per fold):
  case                                : 2, 2, 2, 2, 2
  control                             : 2, 2, 2, 2, 2

split 'by_group_5folds': assignment 7294d…, folds e2e2c…, task sets 27a84…
record         : splits/by_group_5folds.frozen.json
```

The first line names the dataset folder. The command found twenty participants in the canonical
tables, and every setting it was not given is marked `(default)`: all twenty are held out from
pre-training, and they are dealt into five folds of four. With no task sets asked for, the default
mapping makes them from whole folds: fold 0 is the evaluation set, fold 1 the model-selection set,
and folds 2 to 4 the training set. The balance lines show two cases and two controls in every fold.
The last lines give three fingerprints, of who is in which set, of the folds and of the task sets,
and name the record written beside the split. On an Apple M4 Pro the command takes about two seconds
on this folder.

The split file holds one row for each participant:

```python
>>> from riseup.preprocessing import read_frozen_split
>>> read_frozen_split("riseup-demo-study", "by_group_5folds").frame.head(3)
  participant_id       pretrain_set  task_fold     task_set
0       demo-001  pretrain_held_out          3     task_fit
1       demo-002  pretrain_held_out          3     task_fit
2       demo-003  pretrain_held_out          1  task_select
```

[`riseup.preprocessing.read_frozen_split`](../api/read_frozen_split.md) reads a split as an
analysis does, and refuses one that no longer matches its fingerprint;
[`riseup.preprocessing.list_splits`](../api/list_splits.md) lists the splits of a folder.

## What the folder must hold

- The canonical tables' `epochs` table, from which the participants are read, and the
  `dataset_description.json` that declares the format of the tables. When `epochs` is one file
  rather than written in batches, the participants are read from the `coverage` table instead,
  which must then be complete.
- With `--stratify-labelling`, the label file it names, with its entry in the catalogue of labels.
- With `--stratify-column`, the participants file (the study's own table of its participants) and,
  for a column of categories, its description, `participants.json`.
- With `--add-subsets`, the split already frozen under `--name`.

The examples from here on change files, so they run on a copy of the study demo:

```python
>>> import shutil
>>> _ = shutil.copytree("riseup-demo-study", "my-split")
```

## How a split is drawn

Every draw starts from a *seed*, a whole number (`--seed`, 0 by default) that fixes the draw: the
same seed on the same people gives the same split, and another seed another split. From the seed
and each participant's identifier, the command computes a number between 0 and 1 for that person.
[How a split is drawn](../../user-guide/tables/outcome-tables.md#how-a-split-is-drawn) gives the
rules; here is what each option does.

`--pretrain-held-out-fraction` and `--pretrain-select-fraction` give the shares of all participants
held out from pre-training and in pre-training's model-selection set; the rest are in
`pretrain_fit`. A fraction out of its range, two that add up to more than 1, or a draw that leaves
nobody held out, is refused.

`--n-folds K` deals the people held out from pre-training into *K* folds, *K* at least 2 and at
most the number of those people. It has no default, because the number of folds is a choice about
the study. `--fold-rule dealt`, the default, deals the folds within one person of each other in
size; `--fold-rule hash` gives each person the fold their own number falls in, so a person keeps
their fold as people are added, but the folds can be uneven: on the study demo they hold 7, 3, 3,
3 and 4 people. A draw that leaves a fold empty is refused, and the `hash` rule cannot be balanced.

The task sets come from whole folds by default, when there are three folds or more and no
`--fractions`: fold 0 is the evaluation set, fold 1 the model-selection set and the rest the
training set. With two folds there are no task sets, and the output says so. `--no-subsets` asks
for none, and `--add-subsets` (below) chooses another mapping.
`--fractions fit=a,select=b,evaluate=c` draws the task sets person by person instead, the three
fractions each above 0 and summing to exactly 1, written as decimals or as ratios such as `1/3`. Given with `--n-folds`, the folds are
dealt too, and the task sets do not follow them; given alone, the split has no folds, so nothing
cross-validates over it:

```bash
python -m riseup.run.split --data-root my-split --name by_group_holdout --fractions fit=0.6,select=0.2,evaluate=0.2 --stratify-labelling group --dry-run
```

```text
…
outer folds    : none (no --n-folds: the task sets are drawn from fractions alone, so nothing cross-validates over parts)
task sets      : drawn from fractions fit=0.6,select=0.2,evaluate=0.2, person by person within each stratum (seed 0 + 2)
  task_fit      : 12 participants
  task_select   : 4 participants
  task_evaluate : 4 participants
balancing      : labels/group.parquet, label_source_version sha256:167f9…
balance on labels/group.parquet (held-out participants per task set: fit, select, evaluate):
  case                                : 6, 2, 2
  control                             : 6, 2, 2

--dry-run: nothing written. Re-run without it to write and freeze splits/by_group_holdout.parquet.
```

Every setting a split uses is written into its record, the defaults marked as defaults, so the
record alone says how the split was drawn.

## Balancing the split

On a small study, chance alone can leave a fold with no cases. Balancing spreads people evenly
across the folds and the task sets by what is known about them. Each person's *stratum* is their
place among what the split is balanced on: with `--stratify-labelling L`, the set of categories
they hold in the label file `labels/L.parquet`, such as `episode + well`; with `--stratify-column
C`, their value in a column of the participants file that holds one value per person, a number
being cut into bins (`C:q3` for three bins of about equal size, `C:40,60` at the points given).
With several sources, the stratum is the combination of the person's values, and the deal holds
every stratum, and every value of the first source given, within one person of even across the
folds; a later source is balanced only roughly. A participant with no value in a balancing column
is refused unless `--missing C=POLICY` says what to do: `stratum` puts such people in a stratum of
their own, and `exclude` leaves them out of the split, written in no set and counted.
[Balancing](../../user-guide/tables/outcome-tables.md#balancing) gives the rules in full.

Here the demo is balanced on group and sex:

```bash
python -m riseup.run.split --data-root my-split --name by_group_sex --n-folds 5 --stratify-labelling group --stratify-column sex --dry-run
```

```text
…
balancing      : labels/group.parquet, label_source_version sha256:167f9…
                 sex: categorical, as it is; missing: refuse (0 missing); fingerprint sha256:13522…
balance on labels/group.parquet (held-out participants per fold):
  case                                : 2, 2, 2, 2, 2
  control                             : 2, 2, 2, 2, 2
balance on sex (held-out participants per fold):
  female                              : 4, 2, 2, 2, 2
  male                                : 0, 2, 2, 2, 2
  warning: stratum 'case | male' holds 4 held-out participant(s), fewer than the 5 parts: some parts hold none of it
  warning: stratum 'control | male' holds 4 held-out participant(s), fewer than the 5 parts: some parts hold none of it
…
```

Group, the first source, is held exactly. Sex, the second, is balanced only roughly, and the two
warnings say why: the four men in each group cannot reach five folds.

**A category of the label file that could reach every fold, and does not, is refused.** A category
held by at least as many people as there are folds must be in every fold, so that every round of
cross-validation can score it; with task sets drawn from fractions, one held by three people or
more must be in every task set. The refusal calls such a category a *class*: one an analysis may
take as a group. Here the five people with an episode are not spread over task sets of 80, 10 and
10 per cent:

```bash
python -m riseup.run.split --data-root my-split --name by_mood_holdout --fractions fit=0.8,select=0.1,evaluate=0.1 --stratify-labelling mood_state --dry-run
```

```text
REFUSED: a class of the balancing labelling with at least as many held-out participants as parts (or task sets) must reach every one, so that each round can score it, and the deal left it out: 'episode' (held by 5 held-out participant(s)) misses task_evaluate. For the task sets, give the smallest task set a larger fraction, or balance on fewer or coarser strata (fewer sources, a numeric column's bins, a --missing policy)
```

A category held by fewer people, and a stratum that misses a fold, are only warned about.

## A split you drew

`--from-file` freezes a split your study drew elsewhere, from a csv, tsv or parquet file with one
row per participant: `participant_id` is required, and `pretrain_set`, `task_fold` and `task_set`
are optional. A file without `pretrain_set` holds everyone it lists out of pre-training, as a
study that pre-trains nothing means: the command says so, and freezes the split with the column
written in, `pretrain_held_out` on every row, the same split as a file that says so itself. Here
is a split of two folds, written for the demo without `pretrain_set`:

```python
>>> import pandas as pd
>>> people = pd.read_csv("my-split/participants.tsv", sep="\t")
>>> theirs = pd.DataFrame({"participant_id": people["participant_id"].unique()})
>>> theirs["task_fold"] = theirs.index % 2
>>> theirs.to_csv("my-split/theirs.csv", index=False)
```

```bash
python -m riseup.run.split --data-root my-split --name theirs --from-file my-split/theirs.csv --dry-run
```

```text
dataset folder : my-split
supplied       : theirs.csv, 20 participant(s) listed
pretrain_set   : not in theirs.csv, so everyone it lists is held out from pre-training
  pretrain_fit     : 0
  pretrain_select  : 0
  pretrain_held_out: 20
outer folds    : fold 0: 10, fold 1: 10

--dry-run: nothing written. Re-run without it to freeze splits/theirs.parquet.
```

Every participant of the canonical tables must be in the file: those that are not are refused,
with a count, unless `--outside-split` writes them in no set. `--matched-sets PATH` freezes the
study's matched sets with the split. [A split the study
supplies](../../user-guide/tables/outcome-tables.md#a-split-the-study-supplies) and
[Matched sets](../../user-guide/tables/outcome-tables.md#matched-sets) give what each file must
hold, and how it is checked.

## Adding task sets to a frozen split

`--add-subsets` gives a frozen split its task sets, made from the folds it already has, whole folds
only. It draws nothing. Given alone it takes the default mapping; with a mapping such as
`fit=0-2,select=3,evaluate=4` it puts folds 0 to 2 in the training set, fold 3 in the
model-selection set and fold 4 in the evaluation set. Here a split of five folds, frozen with no
task sets, is given them:

```bash
python -m riseup.run.split --data-root my-split --name plain_5folds --n-folds 5 --no-subsets
python -m riseup.run.split --data-root my-split --name plain_5folds --add-subsets fit=0-2,select=3,evaluate=4
```

The second command prints:

```text
dataset folder : my-split
split          : plain_5folds, frozen, 5 outer folds over 20 participants held out from pre-training
task sets      : from whole folds, fit=0-2,select=3,evaluate=4
  task_fit      : folds 0, 1, 2    12 participants
  task_select   : fold 3           4 participants
  task_evaluate : fold 4           4 participants

split 'plain_5folds': task sets d12a6… frozen beside assignment 7294d… and folds 11bcb…
record         : splits/plain_5folds.frozen.json (the previous record kept beside it)
```

Nothing else about the split moves, so adding task sets needs no `--overwrite`, and it works on a
split you supplied too. The same task sets again write nothing. Other task sets, once some are
frozen, need `--overwrite`, and are refused on a split frozen with matched sets or one whose record
RISE UP did not write. A mapping that cannot be read, and a split with no folds, such as one drawn
from fractions alone, are refused.

## Freezing, and drawing again

A split is frozen when it is written, and running the same command again changes nothing:

```bash
python -m riseup.run.split --data-root my-split --name by_group_5folds --n-folds 5 --stratify-labelling group
```

```text
…
split 'by_group_5folds' is already frozen with this assignment (7294d…), these folds and these task sets: nothing written
```

A different draw under a frozen name, here with another seed, is refused:

```bash
python -m riseup.run.split --data-root my-split --name by_group_5folds --n-folds 5 --stratify-labelling group --seed 1
```

```text
REFUSED: split 'by_group_5folds' is frozen (splits/by_group_5folds.frozen.json) with another assignment, other outer folds or other matched sets. A frozen split is never redrawn under its name: freeze this one under a new name, or pass --overwrite to replace it (the previous record is kept beside it).
```

Give the new split a new name. If you do mean to replace the old one, `--overwrite` does, and
keeps its record beside the new one. A split whose record RISE UP did not write is never replaced,
even with `--overwrite`.
[The freeze record](../../user-guide/tables/outcome-tables.md#the-freeze-record) describes what the
record holds.

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `splits/<name>.parquet` | the split: one row for each participant, with `participant_id`, `pretrain_set` and, where the split has them, `task_fold` and `task_set` |
| `splits/<name>.frozen.json` | its record: the fingerprints of who is in which set, of the folds and of the task sets, and every setting the split was drawn with, or the supplied file's name and fingerprint |
| `splits/<name>.frozen.<time>.json` | with `--overwrite` or `--add-subsets`, the record it replaced |
| `splits/<name>_matching.parquet` | with `--matched-sets`, the matched sets |
| `splits/<name>_matching.<time>.parquet` | when `--overwrite` replaces a split that had matched sets with one that has none, the old matched sets, kept so that no reader holds them to the new split |

From Python, [`riseup.preprocessing.freeze_split`](../api/freeze_split.md) is the function the
command freezes with.

## Checking first: `--dry-run`

`--dry-run` draws the split, or reads the file, prints every count, and makes every check the
freeze makes, without writing. It says when the name is already frozen with the same split, in
which case the run would write nothing either. It stops where the run would stop.

## Options

### Naming the split

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder. |
| `--name NAME` | required | The split's name: it is written as `splits/<name>.parquet`. |

### Drawing

A draw names its folds, its fractions or both. Every other setting has a default, which is printed
`(default)` and written into the record.

| Option | Default | Meaning |
|---|---|---|
| `--n-folds K` | no default | Deal the people held out from pre-training into *K* folds, at least 2. |
| `--fractions FRACTIONS` | no default | Draw the task sets from fractions of the people held out from pre-training: `fit=a,select=b,evaluate=c`, each above 0, summing to 1. |
| `--fold-rule RULE` | `dealt`, recorded | With `--n-folds`: `dealt`, folds within one person of each other in size, and balanced; `hash`, each person's fold from their own number, kept as people are added. |
| `--seed SEED` | `0`, recorded | The whole number that fixes the draw; the folds use the seed plus 1, and task sets from fractions the seed plus 2. |
| `--pretrain-held-out-fraction F` | `1`, recorded | The share of all participants held out from pre-training, above 0 and at most 1. |
| `--pretrain-select-fraction F` | `0`, recorded | The share of all participants in pre-training's model-selection set, at least 0 and below 1; the rest is pre-training's training set. |
| `--no-subsets` | off | Make no task sets from the folds. |

### Balancing

| Option | Default | Meaning |
|---|---|---|
| `--stratify-labelling L` | none | Balance on the categories each person holds in `labels/L.parquet`. |
| `--stratify-column C[:BINS]` | none | Balance on a participants column with one value per person: categories as they are, numbers in bins (`C:q3` for three bins of about equal size, `C:40,60` for cut points). Give it again for more columns. |
| `--missing C=POLICY` | none | What a missing value of the balancing column `C` does: `refuse`, which is also what happens when the option is not given; `stratum`, a stratum of its own; `exclude`, the person is left out of the split. |

### A split you drew

| Option | Default | Meaning |
|---|---|---|
| `--from-file PATH` | none | Freeze this csv, tsv or parquet file instead of drawing. |
| `--outside-split` | off | With `--from-file`: write the participants of the canonical tables that the file does not list in no set. |
| `--matched-sets PATH` | none | With `--from-file`: the study's matched sets, frozen with the split. |

### Task sets for a frozen split

| Option | Default | Meaning |
|---|---|---|
| `--add-subsets [MAPPING]` | none | Instead of drawing, give the frozen split its task sets from its folds, such as `fit=2-4,select=1,evaluate=0`; given alone, the default mapping. |

### Writing

| Option | Default | Meaning |
|---|---|---|
| `--overwrite` | off | Replace a split frozen under this name, keeping its previous record. |
| `--dry-run` | off | Draw or check, print every count, and write nothing. |

### Large reads

RISE UP works out how much a command will read before it reads, and refuses a read above a limit
unless you allow it. On a research platform that monitors how much data is read, a very large
read should be a choice, never an accident. This command prices the `coverage` table it reads the
participants from, the label file it balances on, the frozen split given to `--add-subsets`, and a
file given to `--from-file` or `--matched-sets`, before reading each.

| Option | Default | Meaning |
|---|---|---|
| `--byte-budget-gib GIB` | 3 GiB | Refuse to read more than this many GiB. |
| `--force-full-read` | off | Read whatever the size. |

## When it stops or refuses

Every refusal says why, and comes before anything is written. Most begin `REFUSED:`; a refusal of
the options names the option instead.

**The options do not make a split.** A draw with neither `--n-folds` nor `--fractions`, fewer than
two folds, fractions that do not sum to 1, `--fold-rule` without `--n-folds`, a draw's settings
beside `--from-file` or `--add-subsets`, and `--missing` for a column not given to
`--stratify-column` are refused before anything is read, with the exit code 2.

**The folder cannot be read.** A folder that does not exist, from a mistyped path say, is refused
first, before anything is read, with one line naming it and the exit code 2, as every command that
reads a dataset folder answers it: `error: no such dataset folder: my-folder`. A folder with no
`dataset_description.json` or no `epochs` table, a label file to balance on that cannot be read, a
participants file that cannot be read, a file given to `--from-file` that does not exist, and a
read over the limit are refused with the exit code 2 too.

**The split cannot be drawn as asked.** Pre-training fractions out of their range, more folds than
people held out from pre-training, a fold left empty, the `hash` rule with balancing, a balancing
column of text, of numbers without bins or with two values for one person, a missing value without
`--missing`, a category that misses a fold or a task set, and a label file of numbers to balance on
are refused with the exit code 1. Each message says what to change.

**A supplied file breaks a rule.** A file without `participant_id`, a participant listed twice, a
set name RISE UP does not know, and participants of the canonical tables missing from the file
(without `--outside-split`) are refused with the exit code 1.

**The name is frozen with another split.** Without `--overwrite`, the exit code is 1, as above.
With `--add-subsets`, a name under which no split is frozen, a frozen split larger than the limit,
and a mapping that cannot be read are refused with the exit code 1 too.

**Another run is writing the folder, or a model run is reading the split.** While it writes, the
command marks the folder as in use. Before it reads anything, it looks whether another command
holds the mark, or a model run (an experiment, an application of a kept model, an embedding) is
reading the split it would write. If so, it stops at once, a dry run too, with `REFUSING TO START`
and the exit code 4, even where the same split is already frozen and nothing would be written. Run
it again when the other has finished. It looks again when it comes to write, since another may have
started meanwhile. A split under another name is written while a model run reads the folder's other
splits.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Frozen, already frozen with the same split, or a dry run. |
| 1 | Refused: the split cannot be drawn as asked, a supplied file breaks a rule, or the name is frozen with another split; with `--add-subsets`, also a name with no frozen split, one over the limit, or a mapping that cannot be read. |
| 2 | Bad options; a dataset folder that does not exist (`error: no such dataset folder: <folder>`); a folder, label file, participants file or supplied file that cannot be read; or a read over the limit, but for `--add-subsets`. |
| 4 | Another run is writing this folder, or a model run is reading the split; nothing was read. |
| 6 | The computer ran out of memory. Close other programs and run the command again. |
| 130 | Interrupted with Ctrl-C. |
| 143 | Stopped by a termination signal, such as the dashboard's Stop button. |

The code 3, which other commands use for work already done, never arises: a split already frozen
the same way exits with 0.
