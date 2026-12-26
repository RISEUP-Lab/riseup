# `python -m riseup.run.labels`

Write a *label file* into a [dataset folder](../../user-guide/tables/dataset-folder.md): what is
known about each participant that an analysis learns from or is judged against, such as who is a
case and who a control, or a questionnaire score for each recording session. Most studies keep
such facts in their *participants file* (`participants.tsv`, `.csv` or `.parquet`), the study's own
table of its participants, with one row per participant or per session. The command makes the
label file from a column of that file, or checks and adds a file your study wrote, and records in
the folder's catalogue of labels how the file was made.

An analysis needs labels in one shape, each attached to the recording it describes, and it needs
to say afterwards exactly which labels it read. The command gives the labels that shape without
any code, holds them to the rules of a label file, and records a *fingerprint* of the result, a
short code computed from the file's rows, so that a file changed by hand later is refused rather
than read. It makes no choice of its own about what a label means: a cut-off on a score, for one,
comes from you, since `--bands` has no default.

Two words describe every label file. A label is either a *category*, a value that is not a number,
such as `case` or `episode` (the file and the command call it a *state*: the column `label_state`,
`--kind state`), or a *number*, such as a score (the column `label_value`, `--kind value`). And a
label belongs either to a recording *session*, one deployment of a device on a participant
(`--mode session`), or to a dated period, every day from a first date to a last (`--mode span`).
[The outcome tables](../../user-guide/tables/outcome-tables.md#label-files) explains every column
of a label file, the catalogue and the rules a file keeps.

```bash
python -m riseup.run.labels --data-root <folder> --labelling <name> --column <column> --mode session [options]
python -m riseup.run.labels --data-root <folder> --labelling <name> --from-file <file> [options]
```

In the dashboard, the **Labels** step of the Study design tab writes label files with this
command. It runs the command with `--dry-run` first and shows the counts for each category before
anything is written.

```mermaid
flowchart LR
    P["A column of the<br/>participants file"] --> C["riseup.run.labels<br/>builds and checks"]
    F["A label file<br/>you wrote"] --> C
    C --> L["The label file<br/>in labels/"]
    C --> K["Its catalogue entry<br/>labels/_CATALOGUE.json"]
```

The diagram shows the two ways in. A column of the participants file is turned into a label file;
a file you wrote is read as it is. Both are held to the same rules of a label file, and both end
as a label file and its entry in the catalogue.

## An example

The study demo, `riseup-demo-study`, is the `longitudinal` [demo dataset](demo.md) made for
twenty invented people, half in the group `case` and half in the group `control`. Each wears a
wristband for 24 weeks, recorded as six sessions of four weeks, and the participants file has one
row for each session, 112 in all, since two people stop early. Here are the six sessions of one
case:

```python
>>> import pandas as pd
>>> people = pd.read_csv("riseup-demo-study/participants.tsv", sep="\t")
>>> people[people["participant_id"] == "demo-005"][["participant_id", "session_id", "group", "mood_state", "symptom_score"]]
   participant_id session_id group mood_state  symptom_score
24       demo-005     ses-01  case       well             12
25       demo-005     ses-02  case       well              3
26       demo-005     ses-03  case    episode             17
27       demo-005     ses-04  case    episode             27
28       demo-005     ses-05  case    episode             19
29       demo-005     ses-06  case       well              7
```

The participants file's description, `participants.json`, gives `group` and `mood_state` their
`Levels`, each category with what it means, and says that `symptom_score` is a whole number from 0
to 27. The first of the commands that make the study demo writes the folder, and the next three
write a label file from each of these columns:

```bash
python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
python -m riseup.run.labels --data-root riseup-demo-study --labelling group --column group --mode session
python -m riseup.run.labels --data-root riseup-demo-study --labelling mood_state --column mood_state --mode session
python -m riseup.run.labels --data-root riseup-demo-study --labelling symptom_score --column symptom_score --mode session --kind value
```

The first label file prints:

```text
dataset folder : riseup-demo-study
labelling      : labels/group.parquet, session mode
state          : group
placed         : on the participants file's session_id, the store's own session
participants   : 112 row(s) of 20 participant(s) read
label file     : 112 label row(s), 2 state(s)
  case                                         56 row(s),    10 participant(s)  (Case (synthetic))
  control                                      56 row(s),    10 participant(s)  (Control (synthetic))

wrote labels/group.parquet (sha256:167f9…) and its entry in labels/_CATALOGUE.json
```

The first line names the dataset folder. The next say where the file goes, which column holds its
categories, and how each row reached a session: here through the participants file's own
`session_id`, which the command takes to name a session of the [canonical
tables](../../user-guide/tables/canonical-tables.md), the tables of the recordings (*the store* in
the output). The file has 112 rows, one for each session, and two categories, each with its number
of rows and of people and the meaning `participants.json` gives it. The last line names the file
written and its fingerprint. On an Apple M4 Pro each of the three commands takes about two seconds
on this folder.

The second file shows that one person can hold several categories:

```text
label file     : 112 label row(s), 2 state(s)
  episode                                      13 row(s),     5 participant(s)  (In an episode (synthetic))
  well                                         99 row(s),    20 participant(s)  (Well (synthetic))
```

Every one of the twenty people was `well` in some session, and five of them were in an episode in
13 sessions between them, so the people counted under the two categories add up to more than
twenty. The third file keeps the score as a number:

```text
dataset folder : riseup-demo-study
labelling      : labels/symptom_score.parquet, session mode, a value file
value          : symptom_score, a number per session (label_value)
units          : none recorded (participants.json declares no Units for symptom_score)
placed         : on the participants file's session_id, the store's own session
participants   : 112 row(s) of 20 participant(s) read
label file     : 112 label row(s), one per session, of 20 participant(s)
values         : 0 to 27

wrote labels/symptom_score.parquet (sha256:1b076…) and its entry in labels/_CATALOGUE.json
```

The `units` line says that none is recorded, because `participants.json` gives the score no
`Units`; where it does, the catalogue keeps them with the file. A session-mode label file has one
row for each labelled session, with the participant, the session and the label:

```python
>>> from riseup.preprocessing import read_labelling
>>> read_labelling("riseup-demo-study", "group").rows.head(3)
  participant_id session_id label_state
0       demo-001     ses-01     control
1       demo-001     ses-02     control
2       demo-001     ses-03     control
```

[`riseup.preprocessing.read_labelling`](../api/read_labelling.md) reads a label file as an
analysis does, and refuses one that no longer matches its fingerprint.

## What the folder must hold

What the command reads depends on where the labels come from. With `--column` it reads:

- the participants file, whole, which must pass the participants file's own checks; the
  [dataset folder](../../user-guide/tables/dataset-folder.md) page describes it and its
  description, `participants.json`, which is read when it is there;
- in session mode, the folder's recording sessions, from the canonical tables' `coverage` table,
  which has a row for each participant, session and day recorded. A folder holds one `coverage`
  table for each *epoch length* it holds, the slice of time one row of its tables summarises (an
  hour, in the study demo), and every one must be complete. The command also reads the `sessions`
  table when the folder has one, and the `dataset_description.json` that declares the format of
  the tables. The [canonical tables](../../user-guide/tables/canonical-tables.md#the-coverage-table)
  page describes `coverage`;
- in span mode, the participants file's `label_start`, `label_end` and `label_state` columns, and
  none of the canonical tables.

With `--from-file` it reads the file and the folder's `labels/`, and nothing else.

```text
riseup-demo-study/
├── dataset_description.json        declares the tables' format (session mode)
├── participants.tsv                read with --column
├── participants.json               read when present
├── wearables/
│   └── coverage/
│       └── coverage_3600s.parquet  read in session mode: the sessions
└── labels/
    ├── _CATALOGUE.json             written: one entry for each label file
    └── group.parquet               written by this command
```

## How a column becomes a label file

The column's values become the categories as they are written, or with `--kind value` the numbers;
a row with no value gives no row. [Making a label
file](../../user-guide/tables/outcome-tables.md#making-a-label-file) explains what each option
does to the file. What the command adds is what it checks, and what it prints.

### Categories

When `participants.json` gives the column `Levels`, every value must be one of them, and each
category's meaning is printed and kept in the catalogue. Without `Levels` the values are written
unchecked, and the run says so on a line headed `as written`. `participants.json` decides what a
column holds: `Levels` make its values categories, even codes written as digits; a `Format` of
`number` or `integer`, or `Units`, make them numbers; with none of these, the type the file stores
decides. A column of numbers, of true-or-false values or of dates is refused as categories, and so
are `participant_id` and `session_id`.

`--qualifier` adds a second column's value to each category, after a `/`. The examples from here
on change files, so they run on a copy of the study demo:

```python
>>> import shutil
>>> _ = shutil.copytree("riseup-demo-study", "my-labels")
```

```bash
python -m riseup.run.labels --data-root my-labels --labelling group_sex --column group --qualifier sex --mode session --dry-run
```

```text
dataset folder : my-labels
labelling      : labels/group_sex.parquet, session mode
state          : group / sex
…
label file     : 112 label row(s), 4 state(s)
  case/female                                  32 row(s),     6 participant(s)  (Case (synthetic); Female (synthetic))
  case/male                                    24 row(s),     4 participant(s)  (Case (synthetic); Male (synthetic))
  control/female                               32 row(s),     6 participant(s)  (Control (synthetic); Female (synthetic))
  control/male                                 24 row(s),     4 participant(s)  (Control (synthetic); Male (synthetic))

--dry-run: nothing written. Re-run without it to write labels/group_sex.parquet and its catalogue entry.
```

A missing qualifier is left out of the category, and the run counts such rows. With two qualifiers
or more, two different combinations of values could then write the same category: `dep/yes` when
the first qualifier holds `yes` and the second is missing, or the other way round. The command
refuses such a file, naming the columns: write different words in each qualifier column, or an
explicit category such as `unknown` where a value is missing. A value that holds a `/` is refused,
since the category could not be split back into its parts. The dashboard's Labels step does not
offer qualifiers; the command keeps them.

### Numbers

A column of numbers is refused unless you say how to read it, since a score might be meant as a
number or cut into categories:

```bash
python -m riseup.run.labels --data-root my-labels --labelling symptom --column symptom_score --mode session --dry-run
```

```text
REFUSED: participants column 'symptom_score' is read as numeric, and a label state is a code or a word: … A number is a value label: write it as one with --kind value (python -m riseup.run.labels), …; or cut it into named states with --bands, bands= there
```

`--kind value` writes the numbers themselves, one for each session, checking them against the
`Minimum` and `Maximum` that `participants.json` gives. `--bands` cuts them into named categories.
Here the demo's invented score, which has no clinical meaning, is cut into three equal bands for
the example:

```bash
python -m riseup.run.labels --data-root my-labels --labelling symptom_band --column symptom_score --bands "low=:9,mid=9:18,high=18:" --mode session --dry-run
```

```text
dataset folder : my-labels
labelling      : labels/symptom_band.parquet, session mode
state          : symptom_score in bands, low=:9,mid=9:18,high=18:
  low          : symptom_score < 9
  mid          : 9 ≤ symptom_score < 18
  high         : symptom_score ≥ 18
…
label file     : 112 label row(s), 3 state(s)
  high                                         12 row(s),     5 participant(s)  (symptom_score ≥ 18)
  low                                          90 row(s),    20 participant(s)  (symptom_score < 9)
  mid                                          10 row(s),     6 participant(s)  (9 ≤ symptom_score < 18)

--dry-run: nothing written. Re-run without it to write labels/symptom_band.parquet and its catalogue entry.
```

Each band becomes a category, described by its interval, and a value in no band is counted on a
line of its own. The bands enter the fingerprint of the participants columns that the catalogue
records, so a changed threshold changes that fingerprint, which
[`python -m riseup.run.check_tables`](check_tables.md) compares with the participants file. Bands
that overlap are refused before anything is read:

```text
--bands: bands 'low' (the value < 10) and 'high' (the value ≥ 5) overlap: a value in both would hold two states
```

So are a band whose name is not a valid category (letters, digits, `.`, `_` and `-`), a band whose
low end is not below its high end, and a band name given twice. Bands on a column given `Levels`,
which holds codes rather than numbers, are refused once the participants file is read.

### Where the rows go: session mode

In session mode each row of the participants file labels one session of the canonical tables.
Before anything else, the command reads which sessions the folder's tables hold, from their
`coverage` tables; a `coverage` table that is missing or unfinished at any epoch length is refused,
with the command that finishes it, so a label file is never placed on part of a folder.

Without a `sessions` table, the participants file's `session_id` is taken to be the session. Every
row with a label is written; rows naming a session the tables do not hold are written too, and
counted on a line of their own, and a file of which no row names a session the tables hold is
refused. A row with a label and no `session_id` is refused, since it names no session, and so is a
participants file with no `session_id` column in a folder with no `sessions` table.

With a [`sessions` table](../../user-guide/tables/canonical-tables.md#the-sessions-table), which
says which row of the participants file describes each session, each row's label goes to every
session the row describes, and each row of the label file also carries its
[occasion](../../user-guide/tables/outcome-tables.md#occasions) in `occasion_id`. A labelled row
that describes no session is counted and not written. The `sessions` table is first checked against
the tables and the participants file, and refused, with every disagreement listed.

Either way, two rows of the participants file on one session are refused, since a session holds
one label:

```text
REFUSED: 1 session(s) of 1 participant(s) are described by two participants rows or more, and a session holds one state: keep one row per session in the participants file, or label by span
```

### Dated periods: span mode

In span mode each label's period comes from the participants file's `label_start` and `label_end`
columns: the participant held the category on every day from the first to the last, both included.
The canonical tables are not read. The participants file's own check requires `label_state` beside
the two dates, and holds its rows to them: a row fills `label_state` and both dates, or none of the
three, and one person's periods do not overlap. The usual column is therefore `--column
label_state`. Another column may be given: its values are then the categories, over the periods
the dates give, and a row with a category and no dates, or dates and no category, is refused
rather than dropped. A participants file without the date columns is refused:

```text
REFUSED: span mode reads the reserved columns ['label_start', 'label_end'], and the participants file has no ['label_start', 'label_end']; use session mode, or add the spans
```

How the dates must be written is in
[Dates in a span-mode file](../../user-guide/tables/outcome-tables.md#dates-in-a-span-mode-file).
Span mode writes categories only: `--kind value` with `--mode span` is refused.

## A label file you wrote

`--from-file` takes a label file your study wrote, as a csv, tsv or parquet file kept anywhere, and
adds it to the folder as `labels/<name>.parquet`, after the same checks as a file the command
makes. To try it, save the demo's `group` labels the way another tool might have written them:

```python
>>> rows = read_labelling("my-labels", "group").rows
>>> rows.to_csv("my-labels/study_group.csv", index=False)
```

```bash
python -m riseup.run.labels --data-root my-labels --labelling study_group --from-file my-labels/study_group.csv --dry-run
```

```text
dataset folder : my-labels
labelling      : labels/study_group.parquet, session mode
supplied       : study_group.csv, a state per recording session
label file     : 112 label row(s) of 20 participant(s), 2 state(s)
  case                                         56 row(s),    10 participant(s)
  control                                      56 row(s),    10 participant(s)

--dry-run: nothing written. Re-run without it to write labels/study_group.parquet (sha256:167f9…) and its catalogue entry.
```

The file's mode and kind are read from its columns, never given, so `--column`, `--qualifier`,
`--bands`, `--mode` and `--kind` are refused beside `--from-file`. Its fingerprint is the `group`
file's, since its rows are the same. Three things are worth knowing:

- The command does not compare the file's sessions with the sessions of the folder's tables.
- The catalogue entry records the file by its name only, with a fingerprint of its bytes, and the
  categories it holds; the folder it came from is not recorded.
- `PATH` may be the folder's own `labels/<name>.parquet`, a file you copied there by hand: the
  command then checks it and adds it to the catalogue where it is. While the catalogue does not
  list it, no `--overwrite` is needed.

When `labels/` holds files but no catalogue yet, the first file this command writes creates the
catalogue, and from then on a file the catalogue does not list is refused when it is read, until it
is added with `--from-file`. The run names those files, and the command that adds each, before it
writes.

## What it writes

| Path, under the dataset folder | What it is |
|---|---|
| `labels/<name>.parquet` | the label file, its columns in the order of its mode and kind |
| `labels/_CATALOGUE.json` | the catalogue of labels: this file's entry is added, or replaced, and every other entry kept; the catalogue is created when there is none |

The catalogue entry says how the file was made. For a file made from a column: the column and any
qualifiers, the mode, how the rows were placed on sessions, the bands, each category with its
meaning, and the fingerprint of the participants columns it was made from, which
[`python -m riseup.run.check_tables`](check_tables.md) compares with the participants file as it
stands, warning when those columns have changed since. For a file you supplied: the file's name and
a fingerprint of its bytes. Either way, `--description` adds a sentence of your own, and the entry
ends with the fingerprint of the label file's rows, `label_source_version`.
[The catalogue](../../user-guide/tables/outcome-tables.md#the-catalogue) describes every key.

A label file of the same name is replaced only with `--overwrite`, but for a file sealed where it
is, above. Without it the command stops before writing, and exits with 3:

```text
…
labels/group.parquet exists: pass --overwrite to replace it
```

From Python, [`riseup.preprocessing.write_label_file`](../api/write_label_file.md) is the function
the command writes with, and
[`riseup.preprocessing.list_labellings`](../api/list_labellings.md) lists the label files of a
folder.

## Checking first: `--dry-run`

`--dry-run` does everything but write. It reads what the run would read, builds the label file,
makes every check that writing it makes, and prints every category with its counts, or a number
file's range. It stops where the run would stop, but for one case: a label file of the same name
that already exists, which it reports, exiting with 0.

## Options

### Naming the file

| Option | Default | Meaning |
|---|---|---|
| `--data-root FOLDER` | required | The dataset folder. |
| `--labelling NAME` | required | The label file's name, which becomes its file name, `labels/<name>.parquet`: letters, digits, `.`, `_` and `-`. |

### Where the labels come from

Give exactly one of these two.

| Option | Default | Meaning |
|---|---|---|
| `--column COLUMN` | one of the two is required | The participants column whose values become the labels. |
| `--from-file PATH` | one of the two is required | A label file you wrote, csv, tsv or parquet, kept anywhere: checked as a made one is, and written as `labels/<name>.parquet`, its mode and kind read from its columns. |

### How a column becomes labels

These go with `--column` only.

| Option | Default | Meaning |
|---|---|---|
| `--mode MODE` | required with `--column` | `session`: a label for each recording session. `span`: a label over each period that the participants file's `label_start` and `label_end` give. |
| `--kind KIND` | `state` with `--column` | `state`: the column's values are categories. `value`: the column's numbers, one for each session, in session mode only. |
| `--qualifier COLUMN` | none | A participants column whose value is added to each category, after a `/`. Give it again for more, in order. Not with `--kind value`. |
| `--bands NAME=LOW:HIGH,...` | none | Cut the column's numbers into named categories, each band `name=low:high`, `low` included and `high` not, either end left empty to leave it open (`"low=:10,high=20:"`). A value in no band gives no row. Not with `--kind value`. |

### Writing

| Option | Default | Meaning |
|---|---|---|
| `--description TEXT` | none | A sentence saying what the label file is, kept in its catalogue entry. |
| `--overwrite` | off | Replace a label file of this name. |
| `--dry-run` | off | Build and check the file, print every category with its counts, and write nothing. |

### Large reads

RISE UP works out how much a command will read before it reads, and refuses a read above a limit
unless you allow it. On a research platform that monitors how much data is read, a very large
read should be a choice, never an accident. This command reads the participants file or the file
given to `--from-file`, and in session mode the `coverage` tables and the `sessions` table, each
priced before it is read.

| Option | Default | Meaning |
|---|---|---|
| `--byte-budget-gib GIB` | 3 GiB | Refuse to read more than this many GiB. |
| `--force-full-read` | off | Read whatever the size. |

## When it stops or refuses

Every refusal says why, and nothing is written. Most begin `REFUSED:`; a refusal of the options
names the option instead.

**The folder does not exist.** A mistyped path is refused before anything is read, `--from-file`
included, with one line naming it and the exit code 2, as every command that reads a dataset folder
answers it: `error: no such dataset folder: my-folder`.

**The participants file cannot be read.** A folder with no participants file, and a participants
file that breaks one of its own rules (two rows with the same
participant, session and time, or rows out of time order) are refused with the reason, and the
exit code is 1. [`python -m riseup.run.check_tables`](check_tables.md) names the first problem of
the file it finds; run it again after each fix.

**The `coverage` tables are not ready** (session mode). A missing or unfinished `coverage` table is
refused with the command that finishes it, here for a folder whose `coverage` was deleted:

```text
REFUSED: the store's sessions are read from its coverage tables, every one complete, and the coverage table at 3600 s is absent (derive it from the epochs: python -m riseup.run.coverage --data-root my-labels --apply)
```

A folder with no `dataset_description.json` is refused in session mode too, since it does not
declare the format of the tables. A `sessions` table that does not agree with the tables and the
participants file is refused, with every disagreement listed.

**The column cannot become labels.** A column of numbers without `--kind value` or `--bands`, a
column of dates or of true-or-false values, a value outside the column's `Levels`, two rows on one
session, and a file with no label at all are refused, with the exit code 1. Each message says what
to change.

**The catalogue cannot be read.** A `labels/_CATALOGUE.json` that is not valid JSON, or does not
hold a `files` mapping, is refused with the reason and the exit code 1, since the new file could
not be added to it. A mistake in the entry of another label file stops nothing here.

**The read is over the limit.** The command says how much it would read and stops before reading,
with the exit code 2, whichever file it is. Raise `--byte-budget-gib`, or add `--force-full-read`.
A label file that would itself be larger than 3 GiB is refused with the exit code 2 too, whatever
the options say, before it is written.

**The file exists.** Without `--overwrite`, the exit code is 3, as above.

**Another run is writing the folder, or a model run is reading the label file.** While it writes,
the command marks the folder as in use. Before it reads anything, it looks whether another command
holds the mark, or a model run (an experiment, an application of a kept model, an embedding) is
reading the label file it would write. If so, it stops at once, a dry run too, with
`REFUSING TO START` and the exit code 4. Run it again when the other has finished. It looks again
when it comes to write, since another may have started meanwhile. A new label file, under another
name, is written while a model run reads the folder's other label files.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Written, or a dry run. |
| 1 | Refused: the participants file or the catalogue cannot be read, the `coverage` or `sessions` tables are not ready, the column cannot become labels, or the file breaks a rule of a label file. |
| 2 | Bad options, a dataset folder that does not exist (`error: no such dataset folder: <folder>`), a `--labelling` name that cannot be a file name, bands that cannot be read or overlap, a file given to `--from-file` that does not exist or cannot be read, a read over the limit, or a label file that would be over 3 GiB. |
| 3 | A label file of this name exists, and `--overwrite` was not given. |
| 4 | Another run is writing this folder, or a model run is reading the label file; nothing was read. |
| 6 | The computer ran out of memory. Close other programs and run the command again. |
| 130 | Interrupted with Ctrl-C. |
| 143 | Stopped by a termination signal, such as the dashboard's Stop button. |
