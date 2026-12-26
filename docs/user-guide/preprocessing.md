# Preprocessing

Preprocessing is the first step of RISE UP: it turns a study's recordings, in whatever form the
device left them, into the **[canonical tables](tables/canonical-tables.md)**, the same few tables
for every study. These are the entry point shared by everything that follows, from feature
extraction to modelling. This page
explains why the step is needed, what you bring to it, what the tables hold, how each kind of
device reaches them, and which established methods do the work. It ends with an example you can
run.

## Why recordings need preprocessing

A research-grade device records the raw signal. A week of an
[Axivity](devices/axivity.md) on the wrist, sampled 100 times a second, is about 60 million
acceleration samples on each of three axes. None of the questions a study asks is answered by those
samples directly. Was the device worn, or lying on a table? Was its sensor reading gravity
correctly? When did the person fall asleep and wake up? How much did they move in each minute of the
day?

Preprocessing answers those questions once, by published methods, and keeps the answers: for each
minute, how much the person moved, whether the device was worn, and whether they were asleep; for
each night, when the sleep began and ended; for each day, how long the device was worn and whether
that is enough for the day to count. These are the canonical tables. Here is one invented
participant's recording, as preprocessing leaves it:

<figure markdown="span">
  ![One invented participant's 41-hour E4 recording: movement above, skin temperature below, with the minutes classified as asleep and as not worn shaded.](img/demo-recording.svg)
  <figcaption>One invented participant's 41-hour E4 recording, one row per minute. Above, the
  movement in each minute; below, the skin temperature. Blue marks the minutes classified as
  asleep, grey those classified as not worn.</figcaption>
</figure>

On Tuesday afternoon the device was taken off: the movement drops to nothing and the
[skin temperature](sensors/temperature.md) falls towards the temperature of the room, until the
line breaks where it is too cold to be the skin's. Why the grey band
ends a little before the device went back on is explained on the
[accelerometer page](sensors/accelerometer.md), with every other step that drew this figure.

## What you bring: the dataset folder

RISE UP works on one folder per study, the [*dataset folder*](tables/dataset-folder.md). You
provide a description of the study, a list of its participants and the device's files; RISE UP
writes everything else beside them:

```text
my-study/
├── dataset_description.json     you: the study's name, short acronym and file format
├── participants.tsv             you: one row per participant (or per session)
├── participants.json            you, optional: what each column of the participants file means
├── sourcedata/                  you: the device's own files
├── wearables/                   RISE UP: the canonical tables
├── labels/                      you or RISE UP: what is known about each participant's state
├── covariates.tsv               you, optional: dated facts from outside the recording
├── splits/                      you or RISE UP: which participants are used for what
└── features/                    RISE UP: features computed over windows of days
```

Here is what you would supply, as the demo dataset used at the end of this page supplies it. The
study's description, `dataset_description.json`, shortened:

```json
{
  "Name": "RISE UP demo dataset: sessions (synthetic)",
  "Acronym": "demo_sessions",
  "TabularFileFormat": "parquet",
  "DeploymentRegime": "episodic",
  …
}
```

The `Acronym` is a short name, written with the device's name in the `source` column of every row of
`epochs`, `intervals` and `daily` (`demo_sessions_E4` in the demo) so that their origin is never
lost. The `TabularFileFormat` is the format in which RISE UP writes the canonical tables and the
feature tables: `parquet`, `csv` or `tsv` (parquet is the one to choose, because it keeps each
column's type exactly); label files and splits are always parquet. Every step that writes or reads
the tables needs the `TabularFileFormat`. A device's command needs the `Acronym` too (its `--source`
option can give the source instead), and so does every experiment; writing and checking your own
tables works without it. The `DeploymentRegime` is optional and names the first of the two axes on
which studies differ: `"episodic"` when each device is issued for a set wear period and returned,
`"continuous"` when the participant keeps it throughout. It matters when features are computed over windows of days: in an episodic study a gap
between two sessions always breaks a person's timeline, while in a continuous one a short gap may be
bridged.

The [participants file](tables/dataset-folder.md#the-participants-file), here `participants.tsv`,
has one row per recording:

```text
participant_id  session_id  timezone       group    lifestyle    sex     age  symptom_score
sub-demo-001    ses-01      Europe/London  control  more_active  female  64   0
sub-demo-002    ses-01      Europe/London  case     less_active  female  51   20
…
```

It may be `.tsv`, `.csv` or `.parquet`, and must have a `participant_id` column; the other columns
are whatever the study knows about its participants, except a few names RISE UP reserves
(`session_id`, `timestamp`, and `label_state` with `label_start` and `label_end`), which have rules
of their own. A device's command may need more columns, and says so before reading any signal: the
[E4](devices/e4.md) needs each recording's `session_id`, and the `timezone` it was made in, because
the E4 keeps its clock in UTC. Not every route needs the file: the Axivity command runs without one,
though grouping and labelling participants later need it. Preprocessing reads this file and never
writes it, because only the study knows who its participants are.

The device's files go under `sourcedata/`, laid out as the device's page describes. The demo has one
folder per participant and recording:

```text
sourcedata/
└── sub-demo-001/
    └── ses-01/
        └── wearable/
            ├── acc.csv
            ├── bvp.csv
            ├── eda.csv
            └── temp.csv
```

Each device has its own command, and that command builds the whole folder (the
[EmbracePlus](devices/eplus.md) has two, run one after the other), so a study's participants are
expected to have been recorded with the same kind of device. A participant may have several
recordings made at different times. Two recordings of the same person that overlap in time are
refused rather than one being chosen silently, because which one to keep is the study's decision.

**To follow along without data of your own**, make a demo dataset: invented people and invented
data, made on your own computer. In the dashboard, the Dataset tab has a button for it; from a
terminal, it is
[`python -m riseup.run.demo --data-root <an empty folder> --kind <kind>`](../reference/commands/demo.md).
There are three kinds: `sessions`, raw Empatica E4 files to practise processing (the example on
this page); `episodic`, E4-like visits already processed into canonical tables; and
`longitudinal`, months of hourly data from an invented consumer wristband, to practise modelling.

## The canonical tables

Preprocessing writes four tables, under `wearables/` in the dataset folder. Each summarises the
recording at a different grain:

| Table | One row per | Holds |
|---|---|---|
| `epochs` | participant and epoch | the signals summarised over each epoch (movement, steps, temperature, [pulse rate](sensors/pulse.md), [skin conductance](sensors/skin-conductance.md)); whether the device was worn; asleep or awake |
| `coverage` | participant, recording session and day with data | when each session's data begin and end on each day, so a day without data is known to be one |
| `intervals` | participant and night | each night's sleep: when it began and ended, how long the person slept, and quality checks |
| `daily` | participant and complete calendar day | how long the device was worn, whether the day counts as valid, and the day's steps where the device counts them; a day without data between two sessions also has a row, with no wear |

An *epoch* is a fixed slice of time, such as one minute, summarised by one row. A study can hold
the `epochs` table at several epoch lengths, for example minutes and hours, and each length is a
separate table, never mixed with another.

**The columns are the same for every study; which of them are filled depends on the device.** A
device fills the columns it can measure and leaves the rest empty, and an empty column means "not
measured", never zero. Here is which columns each route fills:

| Columns | Axivity AX3, AX6 | Empatica E4 | Empatica EmbracePlus | Consumer wristband |
|---|---|---|---|---|
| movement: `enmo`, `mad` | yes | yes | yes | |
| `steps` | | | | yes |
| `temp_avg` | the device's temperature | skin | skin | |
| pulse rate: `hr_avg` | | from the pulse sensor | from the pulse sensor | the manufacturer's heart rate |
| skin conductance: `eda_*` | | yes | yes | |
| pulse quality: `bvp_quality_mean` | | yes | yes | |
| `wear_flag` | from movement | from movement | from movement | from data coverage |
| `sleep_stage` | yes | yes | yes | |
| night's sleep in `intervals` | yes | yes | yes | the manufacturer's |
| night-time pulse variability: `prv_*` | | yes | yes | |
| `daily`: wear time and valid day | yes | yes | yes | yes |
| `daily`: `steps_total` | | | | yes |

The consumer column is the invented wristband of the `longitudinal` demo; a real consumer device
fills what its manufacturer exports.

Here are three minutes of the participant in the figure:

```text
  participant_id           timestamp      enmo   temp_avg  wear_flag sleep_stage
0   sub-demo-001 2025-02-04 00:00:00  0.010402  33.881557       True        wake
1   sub-demo-001 2025-02-04 00:01:00  0.007250  33.887073       True        wake
2   sub-demo-001 2025-02-04 00:02:00  0.008001  33.892302       True        wake
```

`enmo` is the movement in the minute, in *g*. Each acceleration sample is a vector with three
axes; ENMO, the *Euclidean norm minus one*, takes the length of that vector (the square root of
x² + y² + z²), subtracts 1 *g* for gravity, sets negative values to zero, and averages the result
over the minute. A device lying still reads gravity alone, so its ENMO is zero. `temp_avg` is the
mean temperature in °C, which on the E4 is the skin's temperature. `wear_flag` says whether the
device was worn, and `sleep_stage` is `asleep`, `awake_in_spt` (awake within the night's sleep
period) or `wake`. [The canonical tables](tables/canonical-tables.md) page describes every column,
with its unit and how it is computed.

Three rules hold in every table, and each prevents a mistake that is easy to make with wearable
data. **Times are local**, as the participant's clock showed them, with no time zone attached, so
that 7 am means morning for everyone in the study. **Missing is not zero**: a minute the device
did not measure is stored as missing, so a day the device was off is not mistaken for a day
without movement. And **every row says where it came from**: each row of `epochs`, `intervals` and
`daily` carries a `source`, such as `mystudy_E4`, naming the study and the device.

### What the canonical tables do not do

The tables give every study the same format, not the same scale. RISE UP does not *harmonise*
measurements across devices. An E4 samples acceleration 32 times a second, in steps of 1/64 *g*,
and an Axivity typically 100 times a second, through a different sensor, so the two do not report
the same ENMO for the same minute of the same person. The columns are the same; the values are
comparable within one device, and across devices only with the care any comparison of instruments
needs. The `source` column is what makes that care possible: it lets you keep the devices apart,
or account for them in a model.

## How a study reaches the canonical tables

Every device's data reach the tables through an **adapter**, the piece of RISE UP that knows one
device's file format. There are two kinds of adapter, because devices give two kinds of data, and a
third route for tables you make yourself:

```mermaid
flowchart LR
    R["Research-grade device<br/>raw signal files"] --> RA["Adapter<br/>reads one format"]
    RA --> ACC["Accelerometer pipeline"]
    RA -->|"if the device has the sensor"| EDA["Skin conductance pipeline"]
    RA -->|"if the device has the sensor"| BVP["Pulse pipeline"]
    ACC --> T["Canonical tables"]
    EDA --> T
    BVP --> T
    C["Consumer device<br/>manufacturer's summaries"] --> CA["Adapter"]
    CA --> T
    O["Tables you made yourself"] --> CH["Checks"]
    CH --> T
```

### Research-grade devices

A research-grade device stores its recordings in its own format: the Axivity in one binary `.cwa`
file per recording, the E4 as a folder of CSV files per session, the EmbracePlus as Avro files.
Reading a format is the only thing that differs between devices, so it is the only thing RISE UP
writes once per device. The adapter reads the files and puts their content in one shape, a table
of timestamped samples for each sensor, and knows nothing else about the study.

Everything after the adapter is shared. Each sensor has one **pipeline**, a chain of processing
steps, and every device's signal for that sensor goes through it: the accelerometer of an Axivity
and the accelerometer of an E4 are calibrated, checked for wear and scored for sleep by the same
code. The accelerometer leads. Its pipeline sets the epochs every other sensor is summarised into,
and it alone decides whether the device was worn and whether the person was asleep, because the
established methods for non-wear and sleep are accelerometer methods. Each other sensor is processed
at its own sampling rate and then summarised into the accelerometer's epochs. The temperature needs
no pipeline of its own: it is averaged over each epoch, beside the movement.

A pipeline runs only on a device that has its sensor. The Axivity records acceleration and its own
temperature, so only the accelerometer pipeline runs on it, and its skin conductance and pulse
columns stay empty. The E4 and the EmbracePlus have all four sensors, so all three pipelines run;
`--sensors accelerometer` leaves out the other two, for a quicker build.

| Device | Files | Sensors used | Command | Extra to install |
|---|---|---|---|---|
| [Axivity AX3, AX6](devices/axivity.md) | `.cwa` | accelerometer, the device's own temperature | [`python -m riseup.run.axivity`](../reference/commands/axivity.md) | |
| [Empatica E4](devices/e4.md) | the CSV export | accelerometer, skin temperature, skin conductance, pulse | [`python -m riseup.run.e4`](../reference/commands/e4.md) | `e4` |
| [Empatica EmbracePlus](devices/eplus.md) | the Avro files | accelerometer, skin temperature, skin conductance, pulse | [`python -m riseup.run.eplus_materialize`](../reference/commands/eplus_materialize.md), then [`python -m riseup.run.eplus`](../reference/commands/eplus.md) | `eplus`, and `e4` for skin conductance and pulse |

An extra is installed with the package, as in `pip install "riseup[e4]"`. Each command checks the
folder first, processes the whole study, reports every participant it could not process and why,
and can be stopped and resumed.

### Consumer devices

A consumer device, such as a Fitbit or an Apple Watch, does not share its raw signal. What its
manufacturer exports are summaries its own software has already computed: steps per minute, heart
rate, the night's sleep. There is nothing for a pipeline to process, so a consumer device's adapter
only maps those summaries onto the canonical columns and writes the tables directly.

Two things mean something slightly different on this route. **Wear** cannot be detected from
movement, because there is no movement signal, so it is judged from the data instead: an hour counts
as worn when enough of its minutes carry a heart-rate reading (20 of 60 by default), and a tracker
without a heart-rate sensor reads "unknown" rather than "not worn". **Sleep** is the manufacturer's,
taken as it was exported and never re-derived, and a manufacturer's value that does not mean what a
canonical column means is left empty rather than forced into it.

This release ships no consumer adapter. An adapter for the consumer data of the All of Us Research
Program (Fitbit) is built and will be released later. The `longitudinal` demo shows what a consumer
route produces: months of hourly steps and heart rate for an invented wristband, with wear judged
from coverage. The [Consumer devices](devices/consumer.md) page describes the route in full.

### Your own tables

If RISE UP has no adapter for your device, or your device's software already exports summaries per
minute or per hour, you can write the tables yourself. Make `epochs`, `intervals` and `daily` in
the canonical format and write them with
[`riseup.preprocessing.write_canonical_tables`](../reference/api/write_canonical_tables.md), which
checks each table, then builds and writes the `coverage` table itself (RISE UP always derives it
from `epochs`; you never supply it). If your tables were written some other way, by hand or by
other software, [`python -m riseup.run.coverage --apply`](../reference/commands/coverage.md) adds
the `coverage` table to them. Then
[`python -m riseup.run.check_tables`](../reference/commands/check_tables.md) runs every check the
device commands run and reports on every table at once: for a table that fails, the first rule it
breaks. A problem in the participants file is a warning, and the check still passes. From there,
the rest of RISE UP works on your tables as on any other. The
[Your own tables](devices/own-tables.md) page gives the steps in full.

## Which methods do the work

RISE UP adds no new method where an established one exists. Each step below is a published method
run through a maintained library; the sensor pages give the settings used and every place where
they differ from the library's defaults. Where a library's version departs from the publication,
or a rule is RISE UP's own, the sensor page says so, and the publication's validation does not
carry over unchanged.

| Step | Method | Library |
|---|---|---|
| Correcting the accelerometer's calibration | autocalibration on still periods (van Hees et al. 2014) | [scikit-digital-health](https://github.com/pfizer-opensource/scikit-digital-health) |
| Detecting when the device was not worn | the standard deviation and range of each axis over an hour (van Hees et al. 2013) | scikit-digital-health |
| Measuring movement | ENMO (van Hees et al. 2013) and MAD, the mean amplitude deviation (Vähä-Ypyä et al. 2015) | scikit-digital-health |
| Finding the night's sleep period | HDCZA (van Hees et al. 2018) | scikit-digital-health |
| Scoring each minute asleep or awake | Cole–Kripke (Cole et al. 1992), then Webster's rescoring rules (Webster et al. 1982) | scikit-digital-health; the rescoring is RISE UP's, following pyActigraphy |
| Rejecting poor skin-conductance signal | Kleckner et al. (2018)'s quality rules | RISE UP, following the paper |
| Separating skin conductance into its slow and fast parts | tonic–phasic decomposition | [NeuroKit2](https://github.com/neuropsychology/NeuroKit) (Makowski et al. 2021) |
| Finding heartbeats in the pulse signal | systolic peaks (Elgendi et al. 2013), corrected for artefacts (Lipponen and Tarvainen 2019) | NeuroKit2 |
| Rating the pulse signal's quality | template matching, loosely based on Orphanidou et al. (2015) | NeuroKit2 |
| Measuring each night's [pulse-rate variability](sensors/pulse.md#each-nights-pulse-rate-variability) | RMSSD and SDNN in five-minute windows of the sleep period (Task Force 1996) | NeuroKit2; which windows are kept is RISE UP's own rule |
| Deciding whether a day is valid | at least 16 hours of wear, the default of the reference implementation GGIR (Migueles et al. 2019), as its documentation of its parameters gives it (`includedaycrit`, version 3.4-0) | RISE UP, following GGIR |

Validation, in other words, is the methods' own: RISE UP relies on the studies that validated each
method and on the libraries that implement them, and makes no claim of its own validation. The
[accelerometer page](sensors/accelerometer.md) describes its pipeline step by step, with a paragraph
you can adapt for a paper's methods section.

## The outcome tables

The canonical tables are a ready-to-analyse picture of what the devices recorded. The *outcome
tables* hold what is known about the people who wore them, such as who has a diagnosis and since
when, or each person's age. They are the labels an analysis learns from, and they sit beside the
canonical tables in the same folder.

A **label file**, `labels/<name>.parquet`, records each participant's state: which participants
are cases and which controls, for example, or the dated spans of an illness episode. A study can
hold several, each labelling the same people for a different question: one for mental health and
one for metabolic health, say, as `labels/depression.parquet` and `labels/diabetes.parquet`.
`labels/_CATALOGUE.json` lists them. If the states are already columns of your participants file,
[`python -m riseup.run.labels`](../reference/commands/labels.md) writes the label file from them.

The **covariates table**, `covariates.tsv` (or `.csv` or `.parquet`), holds dated facts from
outside the recording, such as a weight measured on a date, or the first record of a diagnosis.
Each row is one fact, and `covariates.json` says what each one is. A covariate is read as it stood
strictly before the first day of the data it is paired with, so that nothing recorded later leaks
into the analysis.

A **split**, `splits/<name>.parquet`, assigns each participant a role in an analysis: the people a
model is fitted on (the *training set*), the people used to choose between models (the
*model-selection set*, called the validation set in machine learning), and the people it is
finally evaluated on (the *evaluation set*, or test set). A study that pre-trains a model on its
own recordings also records who that model is pre-trained on and who is held out from
pre-training, so that the question that follows is studied only on people the model has never
seen. When a split is written, RISE UP *freezes* it: it records a fingerprint of who is in which
set beside the file, and refuses a file that no longer matches its fingerprint. An analysis can
therefore always say exactly which people it used.
[`python -m riseup.run.split`](../reference/commands/split.md) draws a split, or freezes one the
study supplies. [The outcome tables](tables/outcome-tables.md) gives the rules of all three.

## Every table is checked

Before a table is written, and wherever you bring one of your own, RISE UP checks it against the
declared schema: the columns and their types, that each row's key is unique (one row per
participant and timestamp in `epochs`), and, in every table but `intervals`, that each
participant's rows are in time order. A table that fails is refused, with the reason. It is never
repaired, because a silent repair would hide a problem in the data from the person who has to
understand it.

## An example from start to finish

This example makes the `sessions` demo, four invented people each wearing an Empatica E4 for 41
hours, and processes it:

```bash
python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
python -m riseup.run.e4 --data-root riseup-demo-sessions --sensors accelerometer
```

With `--sensors accelerometer`, the second command processes only the accelerometer and takes
about three seconds per person on a recent laptop (an Apple M4 Pro); with all sensors, the default,
it takes about a minute and a half per person. Then read the tables in Python with
[`riseup.preprocessing.read_canonical_tables`](../reference/api/read_canonical_tables.md):

```python
>>> from riseup.preprocessing import read_canonical_tables
>>> tables = read_canonical_tables("riseup-demo-sessions", epoch_length_s=60)
>>> {name: len(frame) for name, frame in tables.items()}
{'epochs': 9840, 'coverage': 12, 'intervals': 8, 'daily': 4}
```

That is 2,460 minutes for each of the four people. Each has three days of coverage (the evening
the recording began, a full day, and the day it ended, at 1 pm), two nights of sleep, and one row
in `daily`, since only the full day is a complete calendar day. `epoch_length_s=60` chooses the
minute tables, because the command also wrote hourly ones.

## Where to go next

The [accelerometer page](sensors/accelerometer.md) describes the pipeline that leads preprocessing,
step by step. The [E4 page](devices/e4.md) describes one device's route in full, and the
[`python -m riseup.run.e4` page](../reference/commands/e4.md) every option of its command.
[The canonical tables](tables/canonical-tables.md) page describes every column.
