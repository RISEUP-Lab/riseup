# The dataset folder

RISE UP works on one folder per study, the *dataset folder*. You put in it a description of the
study, a list of its participants and the files the devices recorded. RISE UP writes everything it
computes beside them, starting with the **[canonical tables](canonical-tables.md)**, the same few
tables for every study, whatever the device. This page lists the files and folders of a dataset
folder, who writes each and which step reads it, and then goes through the files you supply, field
by field and column by column.

## Why one folder per study

A study's material tends to be scattered: the devices' exports on one disk, a spreadsheet of
participants on another and, once the analysis starts, processed tables, *features* (numbers that
summarise a stretch of days, such as how regular a person's daily rhythm is) and results, all of
which drift away from the data they were computed from. Software then has to be told where each
piece is, every time, and months later nobody is sure which export a result came from.

RISE UP asks for one path instead. The commands that work on a study take its folder as
`--data-root`, the Python functions take the same path, and in the dashboard it is the folder you
open in the Dataset tab. Inside the folder each file has a fixed name and place, so there is
nothing else to configure, and the same command works on any study. Five things follow:

- **Results stay beside their data.** The tables, features and results computed from a study are
  written inside its folder, next to the files they came from.
- **A study is described once.** Its short name and the format of its tables are stated in one
  small file, and every step reads them from there.
- **Your files are read and never changed.** RISE UP does not write the description, the
  participants file or anything under `sourcedata/`. The one exception is
  [`python -m riseup.run.demo`](../../reference/commands/demo.md), which makes a whole practice
  dataset, and only in an empty folder.
- **One command writes at a time.** While a command is building the folder's tables, features,
  labels or splits, it keeps a small file, `_RUNNING.json`, at the top of the folder, and a
  second such command refuses to start. Two commands writing the same tables at once would mix
  their output, and nothing could tell afterwards.
- **Nothing is rewritten under a model.** While a model run (an experiment, an application of a
  kept model, an embedding) reads the folder, it keeps a small file of its own in `_READING/`
  naming what it reads: the tables, and the label files, split and feature sets it reads. A
  command that would write one of those refuses to start and names the model run; a model run in
  turn refuses to start while a command is writing what it reads. A command writing something else (a feature
  set of another configuration, a new label file) runs beside it, and several model runs may read
  the folder at once.

One command builds the tables of the whole folder, so a study's participants are expected to have
been recorded with the same kind of device.

## What the folder holds

Here is a dataset folder as you would prepare it, before RISE UP has written anything. It is the
`sessions` demo dataset: four invented people, each recorded with an [Empatica E4](../devices/e4.md)
wristband in one *session*, that is, one stretch of a device on a participant, from the moment it is
put on until it is taken off or handed back. The examples on this page use this dataset, and you can
make it yourself:

```bash
python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
```

```text
riseup-demo-sessions/
├── dataset_description.json     the study's description
├── participants.json            what each column of the participants file means
├── participants.tsv             the participants file
└── sourcedata/                  the device's files
    ├── sub-demo-001/
    │   └── ses-01/
    │       └── wearable/
    │           ├── acc.csv
    │           ├── bvp.csv
    │           ├── eda.csv
    │           └── temp.csv
    ├── sub-demo-002/
    │   └── …
    ├── sub-demo-003/
    │   └── …
    └── sub-demo-004/
        └── …
```

Preprocessing reads these files and adds one folder, `wearables/`, which holds the canonical tables.
There are four: `epochs`, with one row per *epoch*, a fixed slice of time (here a minute, and an
hour); `coverage`, which says which days hold data; `intervals`, with one row per night of sleep;
and `daily`, with one row per day. Here the [E4's command](../../reference/commands/e4.md) processes
the [accelerometer](../sensors/accelerometer.md):

```bash
python -m riseup.run.e4 --data-root riseup-demo-sessions --sensors accelerometer
```

```text
riseup-demo-sessions/
├── dataset_description.json
├── participants.json
├── participants.tsv
├── sourcedata/
│   └── …
└── wearables/
    ├── _BUILD.json
    ├── coverage/
    │   ├── coverage_3600s.parquet
    │   └── coverage_60s.parquet
    ├── daily.parquet
    ├── epochs/
    │   ├── epoch_3600s.parquet
    │   └── epoch_60s.parquet
    ├── intervals.parquet
    └── qc/
        ├── e4_session_reconciliation.json
        ├── sub-demo-001_qc_summary.json
        └── …
```

Every later step works the same way: it reads what is already in the folder and adds a folder of
its own. The picture shows the order. Preprocessing turns what you bring into the canonical
tables; the later steps compute from those tables, not from the device's files, and they read
your description and participants file too.

```mermaid
flowchart LR
    Y["What you bring<br/>the description, the participants file,<br/>the device's files"] --> P["Preprocessing<br/>the device's command"]
    P --> W["wearables/<br/>the canonical tables"]
    W --> L["Later steps<br/>features, labels, splits,<br/>experiments, results"]
    Y -->|"the description and the participants file"| L
```

The table lists everything RISE UP reads or writes in a dataset folder, in the order of the work.
"You" means you write the file; "RISE UP" means a command or the dashboard writes it.

| Entry | Written by | Holds | Read by |
|---|---|---|---|
| `dataset_description.json` | you | the study's short name, the format of its tables and how the devices were worn | every step |
| `participants.tsv`, `.csv` or `.parquet` | you; required by the E4 and [EmbracePlus](../devices/eplus.md) commands and by the steps that use its columns | one row per participant, or per session | the device's command; labels, splits and experiments; the dashboard |
| `participants.json` | you, optional | what each column of the participants file means | every step that uses a column of the participants file; the dashboard |
| `sourcedata/` | you | the device's own files | the device's command; the dashboard, to show a recording |
| `cache/` | RISE UP | the index of an EmbracePlus study's recordings | the EmbracePlus command |
| `wearables/` | RISE UP, or you when you bring tables you made yourself | the canonical tables | every step after preprocessing |
| `features/` | RISE UP | features computed over windows of days | experiments; the dashboard |
| `labels/` | you or RISE UP | label files: what is known about each participant's state | study design and experiments |
| `covariates.tsv`, `.csv` or `.parquet`, with `covariates.json` | you, optional | dated facts from outside the recording, such as a weight reading | experiments |
| `splits/` | you or RISE UP | which participants form the training, model-selection and evaluation sets (training, validation and test) | experiments |
| `specs/` | RISE UP or you | the definitions of the study's tasks and experiments | experiments |
| `normalisation/` | RISE UP | the statistics that put the signals on a common scale before a network is trained on them | that training |
| `runs/` | RISE UP | what each experiment computed, one folder per run | experiments |
| `analysis/` | RISE UP | the record of each experiment, with its tables of results | the dashboard's Results tab |
| `figures/` | RISE UP | the figures you save from the dashboard, and those of a model's explanation | you |
| `extracts/` | RISE UP | the tables you save from the dashboard, when the dataset folder is in cloud storage | you |
| `_RUNNING.json` | RISE UP | which command is writing, and what it writes; present while one is | the commands that build tables, features, labels and splits; the model runs |
| `_READING/` | RISE UP | one small file for each model run reading the folder, and what it reads; present while one is | the commands that build tables, features, labels and splits |

A command or model run killed outright, or on a computer that has since gone, leaves its file
behind: on the same computer the next command sees that the process has ended and removes it, and a
file left by another computer stays until you remove it, once you know its run has stopped; the
refusal names the file and, for a model run's, gives the command that removes it.

The commands ignore anything else in the folder. The dashboard's Dataset tab lists what it does
not recognise under *Also in this folder*, so that you can tell a stray file from a missing one.

## The study's description: `dataset_description.json`

Once processed, two studies' tables look the same, so every row has to say which study it came
from; and RISE UP has to know in which format to write the tables. Only you know these facts, so
you state them once, in a small file at the top of the folder. It is written in JSON, a plain-text
format of named values that people and programs both read. This is the demo's, shortened where a
`…` shows:

```json
{
  "Name": "RISE UP demo dataset: sessions (synthetic)",
  "DatasetType": "raw",
  "Description": "Invented people and invented data, made by RISE UP's demo generator for learning the software. …",
  "License": "CC-BY-4.0",
  "Authors": [
    "RISE UP"
  ],
  "HowToAcknowledge": "Synthetic data generated by RISE UP … CC BY 4.0.",
  "Acronym": "demo_sessions",
  "TabularFileFormat": "parquet",
  "DeploymentRegime": "episodic",
  "RISEUPVersion": "…",
  "GeneratedBy": [
    …
  ],
  "RISEUPDemo": {
    "kind": "sessions",
    "seed": 0,
    "participants": 4
  }
}
```

Only two of these fields are required. The smallest description that works is therefore:

```json
{
  "Acronym": "mystudy",
  "TabularFileFormat": "parquet"
}
```

| Field | Required | Value | What it does |
|---|---|---|---|
| `Acronym` | yes | a short name, such as `mystudy` | names the study on the rows of its tables and in every result |
| `TabularFileFormat` | yes | `parquet`, `csv` or `tsv` | the format of the canonical tables and of the feature tables |
| `DeploymentRegime` | no | `episodic` or `continuous` | says whether the devices were worn in sessions or continuously |
| `UnusableColumns` | no | columns of the canonical tables, each with a reason | makes an experiment refuse a column that carries nothing in this study |
| `DisclosureFloor` | no | a whole number, 1 or more | limits what is sent to an outside tracking service |
| `Name` | no | the study's full name | shown by the dashboard |
| anything else | no | | kept, and not read |

**`Acronym`** is a short name for the study. Preprocessing joins it to the device's model to fill
the `source` column of the `epochs`, `intervals` and `daily` tables, so that a row's origin is
never lost: every row of the demo's tables says `demo_sessions_E4`.

```python
>>> from riseup.preprocessing import read_canonical_tables
>>> tables = read_canonical_tables("riseup-demo-sessions", tables=["daily"])
>>> tables["daily"]["source"].unique().tolist()
['demo_sessions_E4']
```

([`riseup.preprocessing.read_canonical_tables`](../../reference/api/read_canonical_tables.md) reads
the tables of a dataset folder.) Experiments record the `Acronym` with every result, as the study
the result belongs to.

**`TabularFileFormat`** is the format in which RISE UP writes, and later reads, the canonical
tables under `wearables/` and the feature tables under `features/`. Parquet, a file format for
tables that stores each column's type with the data, is the one to choose: it keeps the types
exactly, which the two text formats cannot, and it is the only format accepted for a dataset
folder in cloud storage. The field does not govern the participants file, whose format is the one
its own extension names, nor the label files and splits, which are always Parquet.

**`DeploymentRegime`** says how the devices were worn: `"episodic"` when each device is issued for
a set wear period and returned (a day or two around each study visit, say, or a week), and
`"continuous"` when the participant keeps the device throughout, however many sessions the
recording holds. The steps that cut a recording into windows of days read it. A window never
joins two sessions unless you ask for it, and in a study declared episodic asking for it is
refused, because between two sessions the device was not on the participant: the gap is a fact
about the study's calendar, not about the person. The dashboard words a gap between sessions
accordingly, and when a model made on one study is applied to a study of the other regime,
RISE UP prints a warning. The demo above and the `episodic` demo declare `episodic`; the
`longitudinal` demo declares `continuous`. See [Features](../features.md).

**`UnusableColumns`** names columns of the `epochs`, `intervals` or `daily` table that are present
but should not be used in this study, each with the reason in a sentence. An experiment asked to
use such a column of `epochs` or `intervals` refuses and quotes your reason, and so does a kept
model applied to the study. The column stays in the tables, and the
[`windowing`](../../reference/commands/windowing.md) command computes features from it like any
other: it is the experiment that then refuses the feature set. A column of `daily` may be declared,
but no step reads that part yet. The `episodic` demo declares one:

```json
  "UnusableColumns": {
    "intervals": {
      "sleep_latency": "The demo's nights begin asleep: sleep latency is 0 on every night."
    }
  },
```

**`DisclosureFloor`** is for data whose terms of use forbid reporting statistics about small
groups of people. It matters only when you ask an experiment to send its metrics to an outside
tracking service, which is off by default: a value is then sent only if it was computed over more
participants than this number, and never over 20 or fewer. RISE UP itself prints, shows and stores
every count exactly, whatever is declared here.

The other fields describe the study to people. The dashboard's Dataset tab shows the `Name`, and
notes a missing name, licence (`License`) or list of authors (`Authors`) without refusing
anything. `DatasetType`, `Description`, `HowToAcknowledge`, `GeneratedBy` and `RISEUPVersion` are
written by the demo command, and no step needs them. `RISEUPDemo` is how the demo command
recognises a demo dataset it made; leave it out of your own file.

### When a field is missing or wrong

Each device's command checks the folder before it reads any recording, and prints a report of what
it found, one line for each requirement (the
[E4 command's page](../../reference/commands/e4.md#an-example) shows one that passes). The
description is the first requirement. A field the command needs that is missing or wrong fails the
check: the report names the field and what to write in it, and the command stops with exit code 1,
having written nothing. Every problem is reported at once, so one round of corrections is enough.
A line marked `[WARN]` does not stop the command. Some warnings name participants whom the build
will refuse, before reading any of their recordings, while it builds everyone else: an Axivity
participant two of whose sessions overlap in time
([Which recordings are processed](../devices/axivity.md#which-recordings-are-processed)), or an
EmbracePlus participant listed under a code whose two bands cannot be told apart
([What you supply](../devices/eplus.md#what-you-supply)). The warning says how to build them.
This is the E4 command's report on a copy of the `sessions` demo dataset whose description
declares no `Acronym`, `"excel"` as its format and a misspelt `DeploymentRegime`, shortened where a
`…` shows:

```text
Checking my-folder against the Empatica E4 adapter: FAILS (3 problem(s))
  [FAIL] dataset_description.json: TabularFileFormat is "excel", not a format the tables can be written in. Write "parquet" (or "csv", "tsv").
  [FAIL] dataset_description.json: declares no Acronym: the study's short name, which begins the source column of every row. Add one, such as "Acronym": "mystudy", or give the command the rows' source (--source).
  [FAIL] dataset_description.json: DeploymentRegime is "episodal", not one RISE UP knows. Write "continuous" or "episodic", or leave the field out.
  [ok  ] session streams: 4 session folder(s) (sub-*/ses-*/wearable/), each with ACC.csv (its name in any case).
…
```

Without the file, the report has one line for it, which says what the smallest description holds:

```text
  [FAIL] dataset_description.json: not found in the dataset folder. Write one there declaring at least {"Acronym": "mystudy", "TabularFileFormat": "parquet"}: the study's short name and the format of the tables.
```

A folder that does not exist, from a mistyped path say, is not checked at all, since there is no
description to ask for: the command prints one line naming the path and stops with exit code 2, as
it does for any option it cannot use:

```text
error: no such dataset folder: my-folder
```

**No description, or no `TabularFileFormat`.** Nothing can be written or read. Besides the device
commands' check, the dashboard's Dataset tab says so when you open the folder, and if you bring
tables you made yourself,
[`python -m riseup.run.check_tables`](../../reference/commands/check_tables.md) reports it as a
failed check.

**No `Acronym`.** A device's command takes the `source` of every row from the `Acronym`, or from
its `--source` option, which fills the column itself; given `--source`, the folder check does not
ask for an `Acronym`. The first EmbracePlus command, which only indexes the recordings, warns of a
missing one instead of stopping. Experiments still refuse to start on a folder that declares none,
so declare it. A blank `Acronym` counts as none, for these commands and for experiments. The
dashboard's Dataset tab lists a missing `Acronym`, as the short name, among the fields RISE UP
needs, and the Preprocess tab asks for the source label instead before it builds the tables.

**A `DeploymentRegime` other than the two.** The device commands' folder check refuses it, as
above, and so does every later step that reads the field. The dashboard shows that refusal:

```text
ValueError: …/dataset_description.json: DeploymentRegime must be one of ('continuous', 'episodic'), got 'episodal'. It is refused rather than read as undeclared, because a value nobody recognises would quietly restore the permissiveness the declaration exists to remove.
```

Leaving the field out is allowed. The dashboard then says that it leaves it to the recordings to
show whether a gap means the device was not worn, or had not been issued yet.

**A malformed `UnusableColumns` or `DisclosureFloor`** is refused by the step that reads it,
rather than read as if nothing were declared: a slip would otherwise let through the column, or
the number, you meant to hold back.

## The participants file

The participants file is the study's list of people: who took part, and whatever the study knows
about each of them, such as a group, an age or a questionnaire score. Preprocessing uses it to
know whose recording is whose; the later steps use its columns to describe the cohort, to build
labels and to balance splits. RISE UP reads it and never writes it, because only the study knows
who its participants are.

It sits at the top of the folder and is named `participants.tsv` (values separated by tabs),
`participants.csv` (by commas) or `participants.parquet`. There may be at most one of the three: two
are refused, because choosing between them is the study's decision. Not every route needs the file.
The E4 and EmbracePlus commands require it; the
[Axivity command](../../reference/commands/axivity.md) runs without one, and so does the check of
tables you made yourself, which warns that grouping and labels will not work until the file is
there. This is the demo's `participants.tsv`, with its tabs widened into columns:

```text
participant_id  session_id  timezone       group    lifestyle    sex     age  symptom_score
sub-demo-001    ses-01      Europe/London  control  more_active  female  64   0
sub-demo-002    ses-01      Europe/London  case     less_active  female  51   20
sub-demo-003    ses-01      Europe/London  control  less_active  female  25   4
sub-demo-004    ses-01      Europe/London  case     more_active  female  38   17
```

### Its rows and columns

**`participant_id` is the only column RISE UP requires.** It must be filled on every row, and it
may use only letters, digits, `.`, `_` and `-`, because identifiers become parts of file names:
the demo's `sub-demo-001` names `wearables/qc/sub-demo-001_qc_summary.json`.

A file may have one row per participant, or several, and two optional columns say what a further
row is. `session_id` names a session; it follows the same rule for its characters, and may be
left empty on a row. `timestamp` is the date, or the date and time, the row's values belong to. A
file that has this column must fill it on every row, and a participant's rows must be in time
order. A row with an empty `timestamp` is reported as missing, with the number of rows that lack
one:

```text
participants: 'timestamp' is missing on 1 row(s); it must be filled on every row
```

Rows out of time order are reported with the number of participants whose rows are, and with the
way to sort them:

```text
participants: 'timestamp' must be monotonically increasing within each participant_id; not sorted for 1 participant(s). The participant_ids are deliberately not shown; sort with df.sort_values(['participant_id', 'timestamp']).
```

The `episodic` demo has both columns. Each of its four people came to several study visits, and
the file has one row per visit, with the score measured that day (the Python example below reads
it). Rows are told apart by `participant_id` together with `session_id` and `timestamp`, where the
file has them: no two rows may agree on all of them.

Every other column is yours, under any name: RISE UP requires none and keeps them all. Three names
are reserved for stating a participant's state in the file itself: `label_state`, with
`label_start` and `label_end` for the days it holds, or with `session_id` for a whole session.
They have rules of their own, and `label_start` and `label_end` also tell rows apart. *Page to
come: The outcome tables.*

### What a device's command needs

A device's command may need more columns, to match each recording to its participant and to place
it in time. It checks for them before reading any signal:

| Device | Participants file | Columns its command needs |
|---|---|---|
| Axivity AX3 and AX6 | optional: preprocessing does not need one; grouping and labels do | none |
| Empatica E4 | required | `participant_id`, `session_id`, `timezone` |
| Empatica EmbracePlus | required | `participant_id`, `session_id`, `device_sn`, `timestamp` |

What each column holds, and why the device needs it, is on the device's card:
[Axivity AX3 and AX6](../devices/axivity.md), [Empatica E4](../devices/e4.md) and
[Empatica EmbracePlus](../devices/eplus.md). For the other two routes, see
[Consumer devices](../devices/consumer.md) and [Your own tables](../devices/own-tables.md).

### How its types are kept

A table saved as text does not say what type each column is, and software that guesses can change
the data without a word. An identifier written `0012` and read as a number becomes 12, and no
longer matches its recording. A state written `None`, meaning "no diagnosis", and read as a
missing value loses a category. RISE UP therefore reads a `.tsv` or `.csv` participants file by
fixed rules:

- `participant_id` and `session_id` are always read as text, exactly as written.
- Only an empty cell and `n/a` mean a missing value. `NA`, `None`, `null` and the like are read as
  the text they are.
- `timestamp`, `label_start` and `label_end` are read as dates, when every value is a full date
  written in ISO 8601 (below).
- A column that `participants.json` gives a list of allowed values (`Levels`, below) is read as
  text, so a code written `01` stays `01`.
- A column other than those three that `participants.json` gives the `Format` `date` (below) is
  read as text, and its dates are held to the forms below, without a time of day, wherever the
  column is used.
- Every other column takes the type pandas works out for it: whole numbers, decimal numbers
  (which a column of whole numbers becomes when one value is missing), true-or-false values
  (`True`, `False`), or text.

Write each date in full, as a calendar date in ISO 8601, the international standard: year, month
and day, as `2025-02-18`. In `timestamp` a date may also carry a time of day, as
`2025-02-18 09:30` or `2025-02-18T09:30:00`, with no time zone, and the seconds may have a decimal
fraction (`09:30:15.250`). A column may mix dates and dates with a time. A date on its own may
also be written without hyphens, as `20250218`; a time does not follow it, since ISO 8601 does
not mix the forms with and without separators in one value, so `20250218T09:30` and
`20250218T093000` are not read.

RISE UP reads only these forms in `timestamp`, `label_start`, `label_end` and a column given the
`Format` `date`, so **a date there is never read as another date, nor as a day it does not
name**. `03/04/2025` is not read as the 4th of March, nor as the 3rd of April, and `2025/02/18` is
not read either, since ISO 8601 separates the parts with hyphens. A year alone, such as `2025` for
a yearly visit, or a year and month, such as `2025-02`, is not read as the 1st of January or the
1st of February: write the day the row belongs to. A column with a value in any other form on any
row, a time zone such as `+01:00` or `Z` included, is left as text, and checking the file (below)
names the column and the first rows that hold one. For a column given the `Format` `date`,
`python -m riseup.run.check_tables` names them too, and a step that uses the column refuses it
until they are corrected. Every message counts the first row of values as row 1, whatever the
file's format, so in a `.csv` or `.tsv` file, whose first line is the header, row 1 is the
file's second line. A column given the `Format` `datetime` is read by pandas' own ISO 8601
reader, which takes more forms of a date, such as `2025/02/18`, `20250218T0930` or a time with a
time zone, and its time of day is optional; but a date there must name its day too. A year alone
or a year and month is not read as the 1st of January or of the month:
`python -m riseup.run.check_tables` names the rows that hold one, and a step that uses the column
refuses it until they are corrected. A column of years is a number: give it the `Format`
`integer`. The message for `timestamp`, where the second row of values holds `03/04/2025`:

```text
participants: 'timestamp' holds a value that is not a calendar date in ISO 8601 without a time zone on 1 row(s): row 2 ('03/04/2025'), counting the first row of values as row 1. Write each date in full, as 2025-02-18 or 20250218, or with a time of day as 2025-02-18 09:30 or 2025-02-18T09:30:00, with no time zone.
```

The file must be saved as UTF-8; a file in another encoding is refused, with the way to save it
again (in Excel, *CSV UTF-8 (Comma delimited)*). A `.parquet` file states its own types and
RISE UP keeps them; there the two identifiers must be saved as text, and a numeric one is reported
as a problem. The format of the participants file is independent of `TabularFileFormat`: a
`participants.tsv` beside Parquet tables, as in the demo, is fine.

### Reading and checking it from Python

[`riseup.preprocessing.read_participants`](../../reference/api/read_participants.md) reads the file
of a dataset folder, whatever its format, by the rules above, and returns it as a pandas DataFrame:

```python
>>> from riseup.preprocessing import read_participants, validate_participants_file
>>> participants = read_participants("riseup-demo-sessions")
>>> participants[["participant_id", "session_id", "timezone", "group", "age"]]
  participant_id session_id       timezone    group  age
0   sub-demo-001     ses-01  Europe/London  control   64
1   sub-demo-002     ses-01  Europe/London     case   51
2   sub-demo-003     ses-01  Europe/London  control   25
3   sub-demo-004     ses-01  Europe/London     case   38
```

The `episodic` demo's file has one row per study visit, 14 rows for its 4 people, and its
`timestamp` column arrives as dates:

```python
>>> visits = read_participants("riseup-demo-episodic")
>>> len(visits), visits["participant_id"].nunique()
(14, 4)
>>> visits[["participant_id", "session_id", "timestamp", "symptom_score", "mood_state"]].head(4)
  participant_id session_id  timestamp  symptom_score mood_state
0   sub-demo-001     ses-01 2025-02-18              0       well
1   sub-demo-001     ses-02 2025-03-18              0       well
2   sub-demo-001     ses-03 2025-04-15              0       well
3   sub-demo-002     ses-01 2025-02-16             23    episode
```

[`riseup.preprocessing.validate_participants_file`](../../reference/api/validate_participants_file.md)
checks the file without reading anything else, and returns the problems it finds as a list of
sentences. An empty list means the file is ready:

```python
>>> validate_participants_file("riseup-demo-sessions")
[]
```

To see a problem, write a file of your own into a new folder. Here the identifier column has the
wrong name:

```python
>>> from pathlib import Path
>>> folder = Path("my-dataset-folder")
>>> folder.mkdir(exist_ok=True)
>>> text = "subject,age,diagnosis\n0012,34,None\n0013,,n/a\n"
>>> _ = (folder / "participants.csv").write_text(text, encoding="utf-8")
>>> for problem in validate_participants_file("my-dataset-folder"):
...     print(problem)
participants: missing required column(s) participant_id. RISE UP needs participant_id to know which recordings belong to which person.
```

With the column renamed the file passes, and reading it shows the rules at work. The identifiers
keep their leading zeros; the empty age and the `n/a` are missing values (which makes `age` a
column of decimal numbers); and `None` is kept as the text it is:

```python
>>> text = "participant_id,age,diagnosis\n0012,34,None\n0013,,n/a\n"
>>> _ = (folder / "participants.csv").write_text(text, encoding="utf-8")
>>> validate_participants_file("my-dataset-folder")
[]
>>> own = read_participants("my-dataset-folder")
>>> own
  participant_id   age diagnosis
0           0012  34.0      None
1           0013   NaN       NaN
>>> own["diagnosis"].tolist()
['None', nan]
```

You rarely need to call the check yourself. A device's command runs it before reading any signal,
and the dashboard's Dataset tab runs it when you open the folder, and shows the people, the
columns, and any identifier that cannot become a file name. Among the other problems it reports
are a missing file, or more than one; an empty or badly formed identifier; two rows that cannot be
told apart; and a participant's rows out of time order. Its messages count rows and never show an
identifier.

## What each column means: `participants.json`

A column called `group` holding `case` and `control`, or `symptom_score` holding 17, means
something to the study and nothing to anyone else, and nothing in the participants file can say
that 17 is a total out of 27. `participants.json`, an optional file beside the participants file,
says it: one entry per column, each saying what the column is and what values it may hold.
RISE UP uses an entry in two ways: it shows the words wherever the column appears in the
dashboard, and it checks the column's values against what the entry allows. Three of the demo's
eight entries:

```json
{
  …
  "group": {
    "Description": "The invented person's group. Synthetic: an invented person, made by RISE UP's demo generator.",
    "Levels": {
      "control": "Synthetic control: no planted episode.",
      "case": "Synthetic case: lower activity and a higher heart rate planted, with a severity held over the recording. No clinical meaning."
    }
  },
  …
  "age": {
    "Description": "The invented person's age. Synthetic: an invented person, made by RISE UP's demo generator.",
    "Format": "integer",
    "Units": "years"
  },
  "symptom_score": {
    "Description": "A synthetic questionnaire total over the last two weeks, following the planted severity. No clinical meaning.",
    "Format": "integer",
    "Minimum": 0,
    "Maximum": 27
  }
}
```

An entry may hold these keys, all optional. They are those of the column descriptions of BIDS
(the Brain Imaging Data Structure), a widely used standard for laying out research data:

| Key | Holds | What RISE UP does with it |
|---|---|---|
| `Description` | a sentence saying what the column is | shows it with the column |
| `LongName` | a short title for the column | uses it as the column's title; without one, the first sentence of the `Description` |
| `Levels` | each value the column may hold, with what it means | treats the column as categories, read as text; reports a value that is not listed |
| `Units` | the unit, such as `years` | shows it; a column with `Units` and neither `Levels` nor `Format` is treated as numbers |
| `Format` | `number`, `integer`, `boolean`, `date` or `datetime`; the other formats of BIDS, such as `string` or `time`, are kinds of text | treats the column as that kind, and reports a value that is not of it (a decimal under `integer`, say); reports a format BIDS does not have |
| `Minimum`, `Maximum` | the smallest and largest value allowed | reports a value outside them |

Any other key is kept and not read. A column with no entry, and every column when the file is
absent, is taken as the type it has in the participants file.

The entry describes and checks; it never supplies a value. The value in the participants file is
the value, whether the study writes codes (`2`) or words (`episode`), and `Levels` says what each
means.

A value that fails its entry does not stop preprocessing, which uses no such column. It is
reported as a warning by `python -m riseup.run.check_tables`, and a later step that is asked to
use the column (to build a label from it, to balance a split on it, or as an input of a model)
refuses until the file or the entry is corrected. An entry for a column the file does not have is
reported too, and read by nothing.

## The device's files: `sourcedata/`

The files a research-grade device recorded go under `sourcedata/`, as the device or its software
exported them. RISE UP reads them and never changes, moves or deletes them, so the folder keeps
the originals. In the layout the demo uses, each recording has a folder of its own,
`sourcedata/<participant_id>/<session_id>/wearable/`, as in the listing at the top of this page.
The two folder names are the recording's identifiers, and they must begin with `sub-` and `ses-`,
as the demo's `sub-demo-001` and `ses-01` do: that is how this layout is recognised. The E4 can
also be read in the layout of its own export, and its command takes a `sourcedata/` with no
`sub-` folder to be in that layout. Which files a device's command reads, and in which layouts,
is on its card: [Axivity AX3 and AX6](../devices/axivity.md),
[Empatica E4](../devices/e4.md) and [Empatica EmbracePlus](../devices/eplus.md). A study that
reaches the canonical tables without raw files has no `sourcedata/`: the `episodic` and
`longitudinal` demos have none, and neither has a study whose tables
[you made yourself](../devices/own-tables.md).

## What RISE UP writes

The rest of the folder is written by RISE UP as the work goes on, each step in a folder of its
own:

- `wearables/` holds the canonical tables, with the
  [build record](canonical-tables.md#the-build-record) (`_BUILD.json`), which says how they were
  built, and the [quality records](canonical-tables.md#the-quality-records) (`qc/`). It is written
  by the device's command, or by you when you bring your own tables. See
  [The canonical tables](canonical-tables.md).
- `cache/` is written for an EmbracePlus study only: an index of its recordings, made by one command
  and read by the next. See
  [Empatica EmbracePlus](../devices/eplus.md#what-the-first-command-leaves-on-disk).
- `features/` holds the features computed over windows of days, in the format
  `TabularFileFormat` declares. There is one folder per *window configuration*: a choice of the
  window's length, the step from one window to the next, and the signal and epoch length the
  features are computed from. See [Features](../features.md).
- `labels/` holds the label files, and `splits/` the splits. A command writes each, or you supply
  your own, as you do the optional covariates file. See [The outcome tables](outcome-tables.md).
- `specs/` holds the definitions of the study's tasks and experiments, written by the dashboard's
  Models tab when you save or launch an experiment, or by hand. See [Study design](../study-design.md)
  and [The experiment spec](../../reference/experiment-spec.md).
- `runs/` and `analysis/` hold what the experiments compute and the record of their results, and
  `normalisation/` the statistics that put the signals on a common scale before a network is
  trained on them. See [Experiments and models](../experiments.md#the-big-picture) and
  [Reading the results](../results.md#where-the-results-are).
- `figures/` holds the figures you save from the dashboard, each with a small file saying how it
  was made, and `extracts/` the tables you save from it when the dataset folder is in cloud
  storage. See [the dashboard's guide](../dashboard.md).

Experiments share some of these folders, so moving or deleting one by hand can break an
experiment.

## Where to go next

- [The canonical tables](canonical-tables.md): every column of the tables under `wearables/`.
- The device cards, for what each device needs in `sourcedata/` and in the participants file:
  [Axivity AX3 and AX6](../devices/axivity.md), [Empatica E4](../devices/e4.md),
  [Empatica EmbracePlus](../devices/eplus.md), [consumer devices](../devices/consumer.md) and
  [your own tables](../devices/own-tables.md).
- [Preprocessing](../preprocessing.md): how a study reaches the canonical tables, and the methods
  that do the work.
- [Getting started](../../getting-started.md): the first steps with RISE UP.
