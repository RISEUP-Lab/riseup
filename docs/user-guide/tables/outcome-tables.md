# The outcome tables

The *outcome tables* hold what is known about the people in a study, beside what their devices
recorded: the label files, which say what is known about each participant's recordings; the
optional covariates table, of dated facts from outside the recording; and the splits, which set
aside the people each analysis is evaluated on. They sit in the [dataset folder](dataset-folder.md),
the folder that holds a study's files and tables, next to the [canonical tables](canonical-tables.md),
and the dashboard's Study design tab and the experiments read them. This page is their reference:
what each file holds, column by column, how it is made and how RISE UP checks it, while
[Study design](../study-design.md) explains the choices these files record.

## Why they are files of their own

The canonical tables say what a device recorded, and nothing about the person who wore it. An
analysis needs more: whether this person is a case or a control, whether this month falls in an
episode of illness, what they scored on a questionnaire at the end of this recording *session* (one
deployment of a device on a participant, the two weeks a wristband was worn, say). That knowledge
changes for reasons of its own. One study asks several questions of the same recordings, a
diagnosis is revised, a new wave of questionnaires arrives. So RISE UP keeps it in files of its
own, and joins it to the recordings only when an analysis runs: it is never written into the
canonical tables, and a new label file never means processing the recordings again.

Keeping these files apart also keeps an analysis honest. A model is judged on people it was not
fitted on, and that judgement only means something if those people were chosen before any model
saw the data, and stayed the same afterwards. The same holds for labels: a result can be repeated
only if the labels it learned from are the ones it says. So when RISE UP writes a label file or a
split, it records the file's *fingerprint*: a short code computed from the file's contents (a SHA-256
hash), so that an edit to the contents shows as a different code. For a split, this is called
*freezing* it. RISE UP then refuses to read a file whose fingerprint has changed. A covariate carries
a date, and is read only as it stood before the recording it is paired with, so that nothing
recorded later leaks into the analysis. [Study design](../study-design.md) says why
these guards matter, and what else can make an evaluation look better than it is.

## The files at a glance

```mermaid
flowchart LR
    P["the participants file"] --> L["the labels command"]
    O["labels the study wrote"] --> L
    L --> LF["labels/<br/>label files and the catalogue"]
    T["the canonical tables<br/>who was recorded"] --> S["the split command"]
    P --> S
    LF --> S
    S --> SP["splits/<br/>splits and their freeze records"]
    C["the covariates table<br/>yours alone"] --> X["an experiment"]
    LF --> X
    SP --> X
```

The figure shows where each file comes from. A label file is written from the columns of the
participants file, or from labels the study wrote itself. A split is drawn over the people the
canonical tables hold, balanced if you ask on a label file or on columns of the participants file.
The covariates table is yours: RISE UP reads it and never writes one. An experiment reads all
three.

| File | Holds | Written by |
|---|---|---|
| `labels/<name>.parquet` | a [label file](#label-files): a category or a number for each recording session, or a category over dated days | the [labels command](../../reference/commands/labels.md), or you from Python |
| `labels/_CATALOGUE.json` | the [catalogue](#the-catalogue): one entry per label file, saying how it was made, with its fingerprint | with each label file |
| `covariates.tsv`, `.csv` or `.parquet` | the [covariates table](#the-covariates-table): dated facts from outside the recording, one per row | you |
| `covariates.json` | what each covariate is | you |
| `splits/<name>.parquet` | a [split](#splits): each participant's sets and fold | the [split command](../../reference/commands/split.md), drawn or from your file |
| `splits/<name>.frozen.json` | its [freeze record](#the-freeze-record): fingerprints, and how the split was drawn | with the split |
| `splits/<name>_matching.parquet` | [matched sets](#matched-sets), when the study supplies them: each case with the controls it is compared with | from your file, with the split |

The [dataset folder card](dataset-folder.md#what-the-folder-holds) lists these files among the rest
of a folder. On the dashboard, the Study design tab lists the label files and splits a folder holds,
and makes new ones with the same two commands.

## A first look

The examples on this page read the study demo, `riseup-demo-study`: 20 invented people who wore a
wristband continuously for months, their recordings cut into sessions of 28 days, each session
closed by a visit at which a symptom score was taken. These commands make it, with its three label
files and a split (a sixth command computes its features, as [Features](../features.md) describes):

```bash
python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
python -m riseup.run.labels --data-root riseup-demo-study --labelling group --column group --mode session
python -m riseup.run.labels --data-root riseup-demo-study --labelling mood_state --column mood_state --mode session
python -m riseup.run.labels --data-root riseup-demo-study --labelling symptom_score --column symptom_score --mode session --kind value
python -m riseup.run.split --data-root riseup-demo-study --name by_group_5folds --n-folds 5 --stratify-labelling group
```

[`riseup.preprocessing.list_labellings`](../../reference/api/list_labellings.md) lists the label
files of a folder. It reads only the folder's listing and the catalogue, never a label file; its
columns include whether the catalogue lists each file, and the fingerprint the catalogue records for
it:

```python
>>> from riseup.preprocessing import list_labellings
>>> list_labellings("riseup-demo-study")[["name", "in_catalogue", "label_source_version"]]
            name  in_catalogue label_source_version
0          group          True  sha256:167f…
1     mood_state          True  sha256:bc67…
2  symptom_score          True  sha256:1b07…
```

[`riseup.preprocessing.read_labelling`](../../reference/api/read_labelling.md) reads one, checks
it, and returns its rows with what the catalogue says of it. Here each person's group, written on
each of their sessions:

```python
>>> from riseup.preprocessing import read_labelling
>>> group = read_labelling("riseup-demo-study", "group")
>>> group.mode, group.kind, group.kept_states
('session', 'state', ('case', 'control'))
>>> group.rows.head(3)
  participant_id session_id label_state
0       demo-001     ses-01     control
1       demo-001     ses-02     control
2       demo-001     ses-03     control
```

[`riseup.preprocessing.list_splits`](../../reference/api/list_splits.md) lists the splits, and
[`riseup.preprocessing.read_frozen_split`](../../reference/api/read_frozen_split.md) reads one and
checks it against its freeze record:

```python
>>> from riseup.preprocessing import list_splits, read_frozen_split
>>> list_splits("riseup-demo-study")
['by_group_5folds']
>>> split = read_frozen_split("riseup-demo-study", "by_group_5folds")
>>> split.frame.head(3)
  participant_id       pretrain_set  task_fold  task_set
0       demo-001  pretrain_held_out          3  task_fit
1       demo-002  pretrain_held_out          3  task_fit
2       demo-003  pretrain_held_out          1  task_select
```

The rest of the page explains every column of these files.

## Label files

### What a label file records

A study knows things about its participants that the recordings cannot tell: who is a case and who
a control, when an episode of illness began and ended, what a person scored on a questionnaire. A
*label* is one such fact, attached to the recordings it describes, and it is what an analysis
learns to predict, or compares groups by. A label is either a *category*, a word such as `case` or
`episode`, or a *number*, such as a questionnaire total. The file calls a category a state, so the
column that holds it is `label_state`, and a file of categories is a *state file*; a file of
numbers holds them in `label_value`, and is a *value file*.

A label also describes a stretch of time, in one of two *modes*. In `session` mode, a label
describes one whole recording session: the study asserts it of everything recorded in that session,
named as the canonical tables name it in `session_id`. The demo's `group` file gives each person's
group on each of their sessions, and its `symptom_score` file the score taken at the visit that
closed each session. In `span` mode, a label is a category over dated days, from `label_start` to
`label_end`, both days included: an episode from 10 February to 23 March, say. A span-mode file
holds categories only; a span-mode value file is refused, because no reader of one is built. A
reader tells a file's mode and kind from its columns.

**A day or a session with no row is unlabelled**, which means unknown. RISE UP never reads it as a
negative, and there is no other way to write a missing label: a row with an empty category is
refused. When a classification joins a label file to the recordings, a window of days with no
label, or with a category that none of its groups takes, is left out rather than counted against
any group. The categories are the study's own words, and RISE UP never interprets them:
`episode` means nothing to it but a value different from `well`. Which categories make up the
groups an analysis tells apart is chosen when the analysis is designed, as
[Study design](../study-design.md) describes.

### The columns

A label file holds exactly the columns of its form, no more and no fewer. RISE UP writes them in
this order, and reads them in any order:

| Form | Columns |
|---|---|
| session mode, categories | `participant_id`, `session_id`, `label_state` |
| session mode, categories, with occasions | `participant_id`, `session_id`, `occasion_id`, `label_state` |
| session mode, numbers | `participant_id`, `session_id`, `label_value` |
| session mode, numbers, with occasions | `participant_id`, `session_id`, `occasion_id`, `label_value` |
| span mode, categories | `participant_id`, `label_start`, `label_end`, `label_state` |

No column of a label file is ever empty:

| Column | Type | Unit | What it holds |
|---|---|---|---|
| `participant_id` | `string` | | The participant, as the participants file and the canonical tables name them: letters, digits, `.`, `_` and `-`. |
| `session_id` | `string` | | Session mode: the recording session the label describes, as the canonical tables name it in `coverage`. One row per participant and session. When an analysis reads the file, a label naming a session the tables do not hold is left out, with a warning, and a file none of whose labels names one is refused. |
| `occasion_id` | `string` | | Session mode, optional: the occasion the session belongs to, which the labels command writes when the dataset folder holds a `sessions` table (below). |
| `label_start` | `datetime64[ns]` | date | Span mode: the first day of the span, a calendar date at midnight. |
| `label_end` | `datetime64[ns]` | date | Span mode: the last day of the span, included, never before `label_start`. |
| `label_state` | `string` | | The category, as the study wrote it. |
| `label_value` | `float64` | the unit the participants dictionary gives the column under `Units`, where it gives one | The number, finite. |

In span mode, one participant's spans may not overlap, since one `label_state` column means one
category per day; a study that labels several conditions per person writes one label file for each.

### Occasions

Usually a row of the participants file describes one session of the canonical tables, the one with
the same `session_id`. Some dataset folders also hold a
[`sessions` table](canonical-tables.md#the-sessions-table), because their sessions were found in the
recordings while the participants file has one row for each assessment of a person (a visit, in a
study that calls it so). One row of the participants file may then describe several sessions, and a
label written from it is written on each of them. An *occasion* is that assessment: the sessions of
one person that one row of the participants file describes. The labels command names it in
`occasion_id` by the row's place among the person's rows, in time order where the participants file
has a `timestamp` column and by `session_id` where it has none: `occasion-01` is the person's first,
and the name is neither a code nor a date. The
rows of one occasion always carry the same category, or the same number, so an analysis can score
each occasion once rather than each of its sessions, a choice [Study design](../study-design.md)
describes.

### Dates in a span-mode file

The dates of a span are whole calendar days. Dates written as text (in a `csv` or `tsv` file, or a
table built in Python) are read only when every one is a full calendar date in ISO 8601, with no
time zone and no space around it, such as `2025-02-18` or `20250218`, which may carry a time of day
(`2025-02-18T00:00`). Anything else is refused, with the rows named: `03/04/2025` is the 3rd of
April in Britain and the 4th of March in the United States, and a reader that guessed would move a
label by a month without a word. A number is never read as a date. Dates stored in a date or
timestamp type with no time zone (a `parquet` file's, or a Python table's) are read as they are, and
the fingerprint is the same whichever of these forms the dates came in. In every form, a date with
a time of day other than midnight is refused rather than rounded, because it means the file is not
what its reader thinks it is; that refusal gives the number of such dates, not their rows.

## The catalogue

A label file is a plain file, and nothing would stop someone from editing it after an analysis had
used it: the next analysis would then learn from other labels under the same name. The catalogue,
`labels/_CATALOGUE.json`, prevents that. It holds one entry for each label file, under `files`, and
every entry carries the file's fingerprint, `label_source_version`: `sha256:` followed by 16
hexadecimal digits, computed from the values of the file's label columns, the same whatever order
the rows are in. `read_labelling`, through which every analysis reads a label file, recomputes it
and **refuses a file whose fingerprint differs from the catalogue's**, with the words "the file
changed after it was catalogued".

Once a folder has a catalogue, a label file it does not list is refused too, so the first catalogue
written makes every other label file already in `labels/` unreadable until it is added. The labels
command names those files before it writes. To change a label file, write it again through the
labels command or from Python, with the option to overwrite: the catalogue entry is rewritten with
the new fingerprint.

A catalogue that is not valid JSON, or holds no `files`, is refused with the reason, and no label
file is read or written until it is mended. A mistake inside one entry concerns that entry's file
alone: `list_labellings` lists every file and warns about that one, and the others are read as
usual.

An entry says how its file was made:

| Key | Holds | Present |
|---|---|---|
| `label_source_version` | the file's fingerprint | always |
| `built_from` | how the labels command made the file from the participants file: the `column` and the `mode`; for a state file, the `qualifiers` and the `separator` joining them; how the rows were placed (`placed_by`: on the participants file's `session_id`, through the `sessions` table, or on the span's dates); a fingerprint of the participants columns read (`participants_fingerprint`); and where they apply, the `bands`, `"kind": "value"` for a value file, and the `sessions` table's fingerprint (`sessions_fingerprint`) | for a file made from participants columns |
| `built_by` | the file the study supplied, by its name, and the SHA-256 of its bytes | for a file the study wrote |
| `states` | the file's categories | for a state file made by the labels command |
| `state_descriptions` | each category's description: from the `Levels` of the participants dictionary where it has them, or, for a file cut into bands, the band's interval | for a state file made from participants columns |
| `units` | the unit of the numbers, from the `Units` of the participants dictionary | for a value file whose column declares a unit |
| `description` | a description of the file | when one is given |

Here is what the catalogue records of the demo's value file:

```python
>>> symptom_score = read_labelling("riseup-demo-study", "symptom_score")
>>> symptom_score.kind, symptom_score.kept_states
('value', ())
>>> symptom_score.entry["built_from"]
{'column': 'symptom_score', 'kind': 'value', 'mode': 'session', 'participants_fingerprint': 'sha256:…', 'placed_by': 'participants_session_id'}
>>> symptom_score.rows["label_value"].agg(["min", "max"])
min     0.0
max    27.0
Name: label_value, dtype: float64
```

A label file edited after it was written is refused. To see it, copy the demo's label files into a
folder of your own, change one category, and read the file again:

```python
>>> import shutil
>>> import pandas as pd
>>> _ = shutil.copytree("riseup-demo-study/labels", "my-outcome-tables/labels")
>>> mood = pd.read_parquet("my-outcome-tables/labels/mood_state.parquet")
>>> mood.loc[0, "label_state"] = "episode"
>>> mood.to_parquet("my-outcome-tables/labels/mood_state.parquet")
>>> try:
...     read_labelling("my-outcome-tables", "mood_state")
... except ValueError as error:
...     print(error)
labels/mood_state.parquet has label_source_version sha256:…, and the catalogue records sha256:bc67…: the file changed after it was catalogued
```

## Making a label file

A label file reaches `labels/` by one of three routes, and each passes the same checks before
anything is written.

**From columns of the participants file.** When the participants file already holds the labels,
one row per session (a `group` column, a questionnaire total), the
[labels command](../../reference/commands/labels.md) writes the file with no code of your own, as
the demo's commands above do: `--column` names the column, and `--mode session` places each row on
its session. The column's values become the categories as they are written, described by the
`Levels` of the participants dictionary where it has them; `--qualifier` appends a second column's
value after a `/` (`depression/acute`). A missing value gives no row. A numeric column is refused
unless you say what to make of it: `--kind value` writes its numbers, and `--bands` cuts them into
categories at thresholds you choose, each band including its lower bound and excluding its upper
one (`--bands "low=:10,high=20:"` writes `low` below 10 and `high` from 20, and no row between). The
thresholds are the study's: RISE UP holds none. With `--mode span`, the command takes each row's
span from the `label_start` and `label_end` columns of the participants file, and its category from
`--column`. The command card gives every option and what each refuses.

**From labels the study wrote.** Labels that need judgement, such as episodes built from clinical
records, are the study's to make. Write them in a `csv`, `tsv` or `parquet` file with the columns
of the form, anywhere, and the labels command checks the file and writes it into `labels/` with its
catalogue entry (`--from-file`). In a text file, only `n/a` and an empty cell count as missing, and
the dates follow the rule above.

**From Python.** [`riseup.preprocessing.write_label_file`](../../reference/api/write_label_file.md)
checks a table of label rows, writes it as `labels/<name>.parquet`, and records its catalogue
entry, returning the fingerprint; with `dry_run=True` it makes every check and writes nothing. Here
it writes a span-mode file of one invented person's episode into the folder of the last example:

```python
>>> from riseup.preprocessing import write_label_file
>>> episodes = pd.DataFrame({
...     "participant_id": ["demo-003", "demo-003"],
...     "label_start": ["2025-02-10", "2025-03-24"],
...     "label_end": ["2025-03-23", "2025-05-04"],
...     "label_state": ["episode", "well"],
... })
>>> write_label_file("my-outcome-tables", "episodes", episodes, mode="span",
...                  entry={"description": "One invented episode"})
'sha256:6ac3…'
>>> read_labelling("my-outcome-tables", "episodes").rows.dtypes
participant_id    string[python]
label_start       datetime64[ns]
label_end         datetime64[ns]
label_state       string[python]
dtype: object
```

The dates were written as text in ISO 8601, so they were read as dates. Written as `03/24/2025`,
one would be refused with its row named, and nothing written:

```python
>>> episodes.loc[1, "label_start"] = "03/24/2025"
>>> try:
...     write_label_file("my-outcome-tables", "episodes", episodes, mode="span", overwrite=True)
... except ValueError as error:
...     print(error)
label file 'episodes': 'label_start' holds a value that is not a calendar date in ISO 8601 without a time zone on 1 row(s): row 2 ('03/24/2025'), counting the first row of values as row 1. Write each date in full, as the text 2025-02-18 or 20250218 with no time of day, or store it as a date: a number is never read as one, nor a time zone.
```

## Reading a label file

`read_labelling` returns a `Labelling`: its `rows`, its `mode` and `kind`, the categories kept
(`kept_states`), its `label_source_version` and its catalogue `entry`. `states=` keeps the rows of
the categories you name, each of which must be in the file; a value file holds no categories, and
refuses it:

```python
>>> episodes_only = read_labelling("riseup-demo-study", "mood_state", states=["episode"])
>>> episodes_only.kept_states, len(episodes_only.rows), episodes_only.rows["participant_id"].nunique()
(('episode',), 13, 5)
```

The reader checks the file, against its form and against the catalogue, and refuses one that fails,
with the reason; it never repairs. It puts the columns in the form's order, and restores a type
where nothing is lost on the way: text
that comes back as plain Python objects becomes `string`, numbers stored as whole numbers become
`float64` where every value fits, and span dates stored in a date or timestamp type with no time
zone, or written as ISO 8601 text, become `datetime64[ns]` dates.

## The covariates table

### Why covariates are read before the recording

A model may need facts that the wearable did not record: a person's weight, whether a condition had
been recorded, how often they had seen a clinician lately. Each such fact has a date, and a fact
dated after the recording it is paired with could not have been known when that recording was made:
a diagnosis recorded the week after an episode began says more about the episode than any wristband
could. So **a covariate is read as it stood strictly before the first day of the window of
recording it is paired with**, and a fact dated on that day is not seen. The covariates table is
supplied by the study, like the participants file, and RISE UP never writes one.

### The files

The table is `covariates.tsv`, `covariates.csv` or `covariates.parquet` at the top of the dataset
folder, exactly one of them, with its dictionary, `covariates.json`, beside it; a table without its
dictionary is refused. The table is long, one row per fact, so a person with twelve weight readings
has twelve rows:

| Column | Type | Unit | What it holds | Empty when |
|---|---|---|---|---|
| `participant_id` | `string` | | The participant, as the participants file names them. | never |
| `date` | `datetime64[ns]` | date | The date of the fact, a calendar date at midnight. | never |
| `name` | `string` | | Which covariate the row holds: a name the dictionary describes. | never |
| `value` | `float64` | the covariate's `unit` | The reading, for a measurement; `1.0` for an event or a count. Finite. | never |

No two rows share a participant, a date and a name. The dates follow the label files' rules.
Dates written as text, in any of the three formats, are read only where every one is a full
calendar date in ISO 8601, with no time zone and no space around it (a time of day may be written),
and anything else is named by its rows. A `parquet` file may also store them as dates (Arrow's
`date32` type) or as timestamps with no time zone, at any precision. In every form, a date with a
time of day other than midnight is reported by the number of such rows, not by the rows. A `value`
in whole numbers, such as the `1` of an event, is read as `1.0`.

The dictionary is a JSON object with one entry per name, and each entry has exactly four keys:

| Key | Holds |
|---|---|
| `kind` | `measurement`, `event` or `count`, below. |
| `unit` | the unit of a measurement's values, as text, or `null`. |
| `derived_from` | a list of words naming whose records the covariate comes from (`["influenza"]`, say), or `[]`; used to refuse leakage, below. |
| `description` | what the covariate is and how it was cleaned, as text, never empty. |

A name may not end in `__missing`: RISE UP uses that ending for the column that says a measurement
was missing.

### Three kinds of fact

The `kind` says what a row means and how it is read. For a window of recording that starts on day
*D*:

| Kind | A row means | Read as | Age limit |
|---|---|---|---|
| `measurement` | a number read on a date, such as a weight | the last value dated before *D* and no older than the age limit; when there is none, missing (`NaN`), and a column `<name>__missing` holds 1 | a whole number of days, at least 1, or none for any age |
| `event` | the first record of something on a date, value 1 | 1 when a row is dated before *D*, else 0 | none: the table holds first records only, so "in the last 30 days" cannot be computed |
| `count` | one occurrence on a date, value 1 | the number of rows dated in the age limit's days before *D* | a whole number of days, required |

An event read as 1 means "recorded before", never "has the condition". A person with no row for a
covariate reads as missing for a measurement, and as 0 for an event or a count. The age limit
changes what a value means, so it has no default: an experiment states it for each covariate it
reads, "any age" included, and refuses a limit that does not fit the kind.
[Experiments and models](../experiments.md#what-a-model-reads) shows how a model reads covariates,
and [The experiment spec](../../reference/experiment-spec.md#covariate-night-and-embedding-sets)
where a spec states each age limit.

A covariate that is made of the same records that decide who belongs to each group would carry the
label into the prediction: a model told that influenza was recorded would find the influenza cases
with no help from the wristband. So an experiment that reads covariates needs its analysis to name,
under `defined_by`, the records that decide its groups, and **refuses any covariate whose
`derived_from` shares a word with them**. The words are compared as written, never interpreted, so
the experiment warns about a word of `defined_by` that no covariate's `derived_from` uses, which may
be a typing error. A set of covariates may exempt names from the rule, with a reason, only if it
holds nothing but exempt names, so an exemption cannot travel inside a larger set.

### An example

This example writes a small invented table and its dictionary into the folder of the earlier
examples: two weight readings and the first record of influenza for `demo-001`, and two clinic
visits for `demo-002`.

```python
>>> import json
>>> table = pd.DataFrame({
...     "participant_id": ["demo-001", "demo-001", "demo-001", "demo-002", "demo-002"],
...     "date": ["2025-01-20", "2025-02-03", "2025-03-02", "2025-02-10", "2025-02-17"],
...     "name": ["weight", "flu", "weight", "clinic_visit", "clinic_visit"],
...     "value": [61.5, 1.0, 62.0, 1.0, 1.0],
... })
>>> table.to_csv("my-outcome-tables/covariates.csv", index=False)
>>> dictionary = {
...     "weight": {"kind": "measurement", "unit": "kg", "derived_from": [],
...                "description": "Body weight measured at a clinic"},
...     "flu": {"kind": "event", "unit": None, "derived_from": ["influenza"],
...             "description": "First record of influenza"},
...     "clinic_visit": {"kind": "count", "unit": None, "derived_from": [],
...                      "description": "A day with a clinic visit"},
... }
>>> with open("my-outcome-tables/covariates.json", "w") as file:
...     json.dump(dictionary, file, indent=2)
```

[`riseup.preprocessing.read_covariates`](../../reference/api/read_covariates.md) reads the table and
its dictionary as they are. It refuses a folder whose table has no dictionary, that holds the table
in two formats, or whose dictionary is not a JSON object, and checks nothing else.
[`riseup.preprocessing.check_covariates`](../../reference/api/check_covariates.md) returns the
problems it finds as a list. It stops at a column of the wrong type, since its later checks need the
right types:

```python
>>> from riseup.preprocessing import check_covariates, read_covariates
>>> covariates, dictionary = read_covariates("my-outcome-tables")
>>> covariates.dtypes
participant_id    string[python]
date              datetime64[ns]
name              string[python]
value                    float64
dtype: object
>>> check_covariates(covariates, dictionary)
[]
```

For a window starting on 2 March 2025, `demo-001`'s weight with an age limit of 30 days is missing:
the reading of 2 March is not before the window, and the one of 20 January is older than 30 days.
For a window starting on 3 March it is 62.0. `flu` reads as 1 for any window starting after 3
February. For a window starting on 17 February, `demo-002`'s `clinic_visit` over 14 days is 1: the
visit of 17 February is not counted.

A date written in another form stays the text it was read as, and `check_covariates` names its row:

```python
>>> table.loc[2, "date"] = "03/02/2025"
>>> table.to_csv("my-outcome-tables/covariates.csv", index=False)
>>> check_covariates(*read_covariates("my-outcome-tables"))
["covariates: 'date' holds a value that is not a calendar date in ISO 8601 without a time zone on 1 row(s): row 3 ('03/02/2025'), counting the table's first row as row 1 (the file's first row of values, when every name was read). Write each date in full, as 2025-02-18 or 20250218 with no time of day; a parquet file may store it as a date or a timestamp instead. A number is never read as a date, nor a date with a time zone"]
```

## Splits

### What a split records

A model is judged by how well it does on people it has never seen, so a study sets those people
aside before any model is fitted. A *split* records that choice, once, for every participant: it is
`splits/<name>.parquet`, one row per participant. It is drawn over people, never over windows of
days, because one person's windows overlap and resemble each other far more than two people's do: a
model evaluated on other windows of people it was fitted on would look better than it is.
[Study design](../study-design.md) gives the reasoning, and how a split serves the two ways of
evaluating a model, hold-out and nested cross-validation.
[Experiment protocols](../models/protocols.md#the-big-picture) shows which people train, choose and
score under each.

| Column | Type | What it holds | Empty when |
|---|---|---|---|
| `participant_id` | `string` | The participant, once. | never |
| `pretrain_set` | `string` | `pretrain_fit`, `pretrain_select` or `pretrain_held_out`: the participant's set for pre-training (fitting a general model on many people's recordings first), below. | the participant is in no set, left out of the split; a file your study supplies may leave the column out, [below](#a-split-the-study-supplies) |
| `task_fold` | `Int64` | The participant's fold, from 0 to *K* − 1, where *K* is the number of folds. | the participant is not in `pretrain_held_out`; the column is absent from a split with no folds |
| `task_set` | `string` | `task_fit`, `task_select` or `task_evaluate`: the participant's set for an analysis. | the participant is not in `pretrain_held_out`; the column is absent from a split with no task sets |

Any other column a study's own split carries is kept as written, and not checked.

### The sets

A study that pre-trains a model on its own recordings records who that model is pre-trained on
(`pretrain_fit`, and `pretrain_select` to choose between versions of it) and who is held out from
pre-training (`pretrain_held_out`), so that the question that follows is studied only on people the
pre-trained model has never seen. With no pre-training, which is what the split command does unless
asked, everyone is in `pretrain_held_out`, as in the demo's split.

An analysis then uses only the people of `pretrain_held_out`, in one of two ways, each with its own
column. Their *folds* are the *K* groups they are dealt into, numbered from 0, for
cross-validation, in which each fold takes its turn as the people a model is evaluated on. Their
*task sets* are the three sets of a hold-out: the *training set* (`task_fit`), on which a model is
fitted; the *model-selection set* (`task_select`, called the validation set in machine learning), on
which settings are chosen; and the *evaluation set* (`task_evaluate`, the test set), on which the
chosen model is scored. The split command makes the task sets from whole folds,
by default fold 0 as the evaluation set, fold 1 as the model-selection set and the rest as the
training set, so that one split serves both; it needs at least three folds for that. It can draw
them instead person by person from shares you give (`--fractions`); drawn that way without
`--n-folds`, a split has no folds.

The demo's split dealt its 20 people into five folds of four, two cases and two controls in each,
and made its task sets from them:

```python
>>> people = group.rows.drop_duplicates("participant_id")[["participant_id", "label_state"]]
>>> by_person = split.frame.merge(people, on="participant_id")
>>> pd.crosstab(by_person["task_fold"], by_person["label_state"])
label_state  case  control
task_fold
0               2        2
1               2        2
2               2        2
3               2        2
4               2        2
>>> split.frame["task_set"].value_counts()
task_set
task_fit         12
task_select       4
task_evaluate     4
Name: count, dtype: Int64
```

### How a split is drawn

The [split command](../../reference/commands/split.md) draws a split over the people of the
canonical tables in three steps. The draws use a *hash*, a fixed scrambling (SHA-256) of the
participant's id and a *seed* into a number between 0 and 1. The seed is 0 by default; the folds use
the seed plus 1, and task sets drawn from shares the seed plus 2:

1. Each person's pre-training set comes from their hash compared with the fractions asked for, so it
   depends on their id and the seed alone: a person added later moves nobody.
2. The people of `pretrain_held_out` are dealt into *K* folds, when you ask for folds with
   `--n-folds`, which has no default.
3. The task sets are made from the folds, or drawn from shares.

The folds are dealt by one of two rules. By default (`--fold-rule dealt`), people are taken in the
order of their hash and dealt to folds 0, 1, …, *K* − 1, 0, … in turn, so the folds' sizes differ by
at most one person, as the folds of scikit-learn's
[`KFold`](https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.KFold.html)
(version 1.9.0) do. The deal is not stable as a cohort grows: one person added moves everyone dealt
after them by one fold. The other rule (`--fold-rule hash`) puts each person in the fold their own
hash falls in, which stays the same as a cohort grows, but may leave the folds uneven on a small
cohort; a split with an empty fold is refused, and this rule cannot balance. Because a split is
frozen once, stability matters only when a cohort is drawn again.

### Balancing

A fold with no case in it cannot score a classification of cases and controls, and a fold of men
alone says little about women. So the deal can balance the folds and task sets on what is known of
each person. `--stratify-labelling` balances on a label file: each person's *stratum* is the set of
categories they hold in it (`case`, say, or `episode + well`), and `unlabelled` for a person with
none; a value file holds no categories, and is refused. `--stratify-column` balances on a column of
the participants file that holds one value per person: a category as it is, a number only cut into
bins, by quantiles (`age:q3`) or at cut points you give, and a text column only once the
participants dictionary lists its categories under `Levels`. A missing value is refused unless you
say otherwise (`--missing age=stratum` makes it a stratum of its own, `--missing age=exclude` leaves
the person out of the split).

People are dealt within each stratum, by one count running across the strata, so every fold holds
its share of every stratum within one person. When you balance on several sources, the strata are
their combinations, and only the first source is held within one person per fold; a later one is
balanced only approximately, so on a small cohort balance on a label file and at most one column.
The command prints each source's balance per fold after the draw.

What it refuses and what it only warns about follows from what a fold can hold. A category of the
balancing label file that has at least *K* people (or at least three, for task sets drawn from
shares) could reach every fold, so a draw in which it misses one is refused, naming the category. A
category with fewer people cannot reach every fold, and is warned about: an analysis that takes it
as a group is refused when it is planned. A stratum is a means of balancing, not a group, so one
smaller than *K*, or missing from a task set, is only warned about.

### A split the study supplies

A study may have drawn its split already, by rules of its own. Give the split command the file
(`--from-file`, in `tsv`, `csv` or `parquet`) with `participant_id`, and `pretrain_set`,
`task_fold` and `task_set` if it has them: it checks the file as a reader would and freezes it,
keeping any other columns. A participant of the canonical tables that the file does not list is
refused, unless `--outside-split` writes them in no set; a participant the file lists and the
canonical tables do not hold is kept, and read by no analysis. A file that names its sets in other
words, such as a column `split` holding `train`, `val` and `test`, is refused with the names RISE UP
reads in their place: nothing is renamed on reading. From Python,
[`riseup.preprocessing.freeze_split`](../../reference/api/freeze_split.md) freezes a table of the
same columns, with the provenance you give it.

A file without `pretrain_set` holds everyone it lists out of pre-training, which is what a study
that pre-trains nothing means. The command says so, and freezes the split with the column written
in, `pretrain_held_out` on every row, so it is the same split, with the same fingerprint, as a file
that gave everyone `pretrain_held_out`. Such a split cannot be used to pre-train a model, since
nobody is left to pre-train on.

### Matched sets

In a case-control comparison, each case may be compared with chosen controls, over chosen dates. A
study that drew such *matched sets* supplies them with its split (`--matched-sets`, beside
`--from-file`), and they are frozen with it as `splits/<name>_matching.parquet`, one row per member
of a set:

| Column | Type | What it holds |
|---|---|---|
| `set_id` | `int64` | The set's number. |
| `task` | `string` | The kind of analysis the set is for: analyses read the sets marked `trait`, a comparison between people. |
| `labelling` | `string` | The label file the case comes from, by its name. |
| `case_state` | `string` | The case's category in that file. |
| `role` | `string` | `case` or `control`. |
| `participant_id` | `string` | The member. |
| `rank` | `int64` | 0 for the case; 1, 2, … for its controls, in the order they were chosen. |
| `window_start`, `window_end` | `datetime64[ns]` | The first and last day the member contributes, both included. |
| `match_rule` | `int8`, optional | Which of the study's rules chose the set's controls: 0 its first rule, 1 to 3 the fallbacks tried after it, the same on every row of a set. |

Matched sets are frozen only with a split that has folds. Every member must be in
`pretrain_held_out`, every set inside one fold and one task set, each set must hold exactly one case,
and no window may end before it starts. `task`, `labelling` and `case_state` are not checked.

### The freeze record

When a split is written, RISE UP *freezes* it: it writes `splits/<name>.frozen.json` beside it, a
record of who is in which set. The split command and `freeze_split` freeze every split they write.
The record holds:

| Key | Holds |
|---|---|
| `split`, `file` | the split's name and file |
| `assignment_hash` | a fingerprint of who is in each pre-training set |
| `fold_assignment_hash` | a fingerprint of who is in each fold; `null` for a split with no folds |
| `subset_assignment_hash` | a fingerprint of who is in each task set, for a split with task sets |
| `subsets` | where the task sets came from: from the folds, with which folds went to each set (`mapping`), from shares (`fractions`), or supplied with the file; and when they were frozen |
| `matching_hash` | a fingerprint of the matched sets, for a split with them |
| `provenance` | how the split was drawn |
| `frozen` | when it was frozen, in UTC |
| `frozen_by` | the RISE UP function that froze it |

A drawn split's `provenance` holds every setting used, so the same draw can be made again on the
same people: the `strategy`,
the `seed`, the pre-training fractions, the number of folds and the fold rule, each source it was
balanced on (a label file with its `label_source_version`, so you can tell which version of the
file the folds were balanced on; a column with its bins, its missing-value rule and a fingerprint of
its values), how many people were left out, the task sets' source, and, under `defaults`, which of
these settings you did not give:

```python
>>> split.record["provenance"]["defaults"]
['fold_rule', 'pretrain_held_out_fraction', 'pretrain_select_fraction', 'seed', 'subsets']
>>> split.record["provenance"]["balanced_on"]
[{'labelling': 'group', 'label_source_version': 'sha256:167f…'}]
```

A supplied split's provenance names the file it came from and the SHA-256 of its bytes, with the
counts of people written in no set and of people the canonical tables do not hold. A split frozen
from Python holds the provenance it was given; when that names, under `label_versions`, the
`label_source_version` of each label file the split's people were chosen from, an analysis refuses
any of those files read at another version.

`read_frozen_split` recomputes the fingerprints of the pre-training sets, the folds and the task
sets, and refuses a split that disagrees with its record, so a model-selection or evaluation set
cannot change quietly once results exist. The matched sets' fingerprint is checked when an analysis
reads them:

```python
>>> _ = shutil.copytree("riseup-demo-study/splits", "my-outcome-tables/splits")
>>> moved = pd.read_parquet("my-outcome-tables/splits/by_group_5folds.parquet")
>>> moved.loc[0, "task_set"] = "task_evaluate"
>>> moved.to_parquet("my-outcome-tables/splits/by_group_5folds.parquet")
>>> try:
...     read_frozen_split("my-outcome-tables", "by_group_5folds")
... except ValueError as error:
...     print(error)
splits/by_group_5folds.parquet holds task sets …, and by_group_5folds.frozen.json froze task sets 27a8…: the task sets changed after they were frozen
```

A split with no freeze record is refused as well, unless you pass `allow_unfrozen=True`, because a
run on an unfrozen split is a run on a split that may still change.

A frozen name keeps its people. Freezing the same sets, folds and task sets again writes nothing;
freezing others under the same name is refused unless you ask to overwrite (`--overwrite`), which
keeps the previous record beside the new one as `<name>.frozen.<time>.json`. A different split
should take a new name, `my_split_v2` after `my_split_v1`. A split frozen without task sets can be
given them later from its folds (`--add-subsets`, with the default mapping or one you give, such as
`fit=0-2,select=3,evaluate=4`): nothing else moves, so no overwrite is needed, and the previous
record is kept beside the new one. Task sets once frozen change only with an overwrite, and never on
a split with matched sets.

## How each file is checked

Each file has its own reader, and each reader checks what it reads in its own way:

| File | Read by | What the reader does |
|---|---|---|
| label files | `read_labelling` | checks the form and the catalogue, and refuses a file that fails, with the reason; never repairs, but restores a type where nothing is lost |
| splits | `read_frozen_split` | checks the columns and their values, recomputes the fingerprints of the sets, folds and task sets, and refuses a split that fails; restores a type where nothing is lost (a fold stored as whole numbers in another type becomes `Int64`); refuses a split with no record unless `allow_unfrozen=True` |
| covariates | `read_covariates` | refuses a table with no dictionary, two table formats, or a dictionary that is not a JSON object; checks nothing else, and returns the table and its dictionary as read, but restores a type where nothing is lost (dates, whole numbers) |

`check_covariates` returns the problems of a covariates table and its dictionary as a list. An
experiment whose models read covariates reads only the rows of the covariates its sets name, with
the whole dictionary, and refuses them if `check_covariates` finds a problem in them. The writers
make the same checks before they write: the labels command and `write_label_file` refuse a label
file its reader would refuse, and the split command and `freeze_split` a split. [`python -m
riseup.run.check_tables`](../../reference/commands/check_tables.md) reads every label file and split
of a folder as an analysis reads them, checks its covariates table with `check_covariates`, and
reports each problem as a warning; it also warns when the participants columns a label file was made
from have changed since it was written.

## Where to go next

- [Study design](../study-design.md): the question an analysis asks, and the choices these files
  record.
- The commands: [`python -m riseup.run.labels`](../../reference/commands/labels.md) and
  [`python -m riseup.run.split`](../../reference/commands/split.md), with every option.
- The functions: [`list_labellings`](../../reference/api/list_labellings.md),
  [`read_labelling`](../../reference/api/read_labelling.md),
  [`write_label_file`](../../reference/api/write_label_file.md),
  [`read_covariates`](../../reference/api/read_covariates.md),
  [`check_covariates`](../../reference/api/check_covariates.md),
  [`list_splits`](../../reference/api/list_splits.md),
  [`read_frozen_split`](../../reference/api/read_frozen_split.md) and
  [`freeze_split`](../../reference/api/freeze_split.md).
- [The dataset folder](dataset-folder.md): every file of a folder, and the participants file the
  label files are made from.
- [Experiments and models](../experiments.md): how the experiments read these files.
