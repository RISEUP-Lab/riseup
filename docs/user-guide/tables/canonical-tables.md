# The canonical tables

The canonical tables are what preprocessing writes for every study: `epochs`, `coverage`,
`intervals` and `daily`, and for some studies a small fifth table, `sessions`. They sit under
`wearables/` in the *dataset folder*, the folder that holds a study's files and tables, and they are
what every later step of RISE UP reads. This page is their reference: for each table it says what
one row is, and for every column its type, its unit, how it is computed, when it is empty and
which devices fill it. The [preprocessing page](../preprocessing.md) introduces the tables and how
a study reaches them, and the sensor pages explain the methods; this page links to both.

## Why every study has the same columns

Devices do not measure the same things. An [Axivity](../devices/axivity.md) records movement and its
own [temperature](../sensors/temperature.md). An [Empatica E4](../devices/e4.md) also records the
[pulse](../sensors/pulse.md) and [skin conductance](../sensors/skin-conductance.md). A
[consumer wristband](../devices/consumer.md) exports steps and a heart rate that its manufacturer
has already computed. If each device had tables of its own, every analysis would have to be written
once per device.

The canonical tables therefore have one fixed set of columns, the same for every study. A device
fills the columns it can measure and leaves the others empty, and an empty value always means "not
measured". So before you use a column, three questions need an answer: does your device fill it,
what exactly does it hold, and when is it empty on a row? The tables on this page answer them,
column by column.

Which columns are filled depends on the *route* by which a study reached the tables. The
preprocessing page describes three, and the last column of each table below, *Filled by*, names
them:

- **Research-grade devices** record the raw signal, and RISE UP computes the columns from it, with
  one *pipeline*, a chain of processing steps, for each sensor. They are the Axivity AX3 and AX6,
  the Empatica E4 and the [Empatica EmbracePlus](../devices/eplus.md); where they differ, the table
  names the device.
- **A consumer device** exports summaries its manufacturer computed, and an *adapter*, the code
  that knows one device's format, maps them onto the columns.
- **Your own tables** hold what you put in them: you fill the columns your data have and leave
  the others empty. The [page on your own tables](../devices/own-tables.md) says how to write
  them.

This release ships no consumer adapter. An adapter for the consumer data of the All of Us Research
Program (Fitbit) is built and will be released later. What "consumer" fills is therefore given as
the invented wristband of the `longitudinal` demo dataset fills it; a real consumer device fills
what its manufacturer exports.

## The tables at a glance

Each table summarises the recording at a different grain:

```mermaid
flowchart LR
    E["epochs<br/>one row per epoch"] --> H["epochs at a longer epoch<br/>hourly by default"]
    E --> C["coverage<br/>one row per session and day with data"]
    E --> D["daily<br/>one row per calendar day"]
    S["The night's sleep<br/>detected, or the manufacturer's"] --> I["intervals<br/>one row per night"]
```

An *epoch* is a fixed slice of time, such as one minute, that one row summarises. A *session* is
one deployment of a device on a participant: the two days an E4 was worn around a clinic
appointment, say. A night's *sleep period* is the long stretch in which the person lay down to
sleep. The diagram shows what to expect when you read the tables. `coverage` is always computed
from `epochs`, and so is `daily` on every route RISE UP builds, so they do not contradict it. A
study may hold `epochs` at more than one epoch length. And `intervals` comes from the analysis of
sleep, not from a column of `epochs`.

| Table | One row per | Key |
|---|---|---|
| [`epochs`](#the-epochs-table) | participant and epoch | `participant_id`, `timestamp` |
| [`coverage`](#the-coverage-table) | participant, session and calendar day with data | `participant_id`, `first_epoch` |
| [`intervals`](#the-intervals-table) | participant and night with a sleep period | `participant_id`, `night_date` |
| [`daily`](#the-daily-table) | participant and calendar day | `participant_id`, `date` |
| [`sessions`](#the-sessions-table) (optional) | participant and session | `participant_id`, `session_id` |

The *key* is the set of columns that identifies a row: no two rows of a table share it.

## A first look

You read the tables with
[`riseup.preprocessing.read_canonical_tables`](../../reference/api/read_canonical_tables.md), which
returns one pandas DataFrame per table; it can also read a few columns or a few participants only,
as its page shows. The examples on this page use the demo datasets, invented people and invented
data; [Getting started](../../getting-started.md#make-a-demo-dataset) says how to make them. The
`sessions` demo holds four people who each wore an E4 for 41 hours, processed here from the
[accelerometer](../sensors/accelerometer.md) alone:

```python
>>> from riseup.preprocessing import read_canonical_tables
>>> tables = read_canonical_tables("riseup-demo-sessions", epoch_length_s=60)
>>> {name: frame.shape for name, frame in tables.items()}
{'epochs': (9840, 18), 'coverage': (12, 7), 'intervals': (8, 25), 'daily': (4, 11)}
```

`epoch_length_s=60` chooses the minute tables, because this folder also holds hourly ones. Every
column comes back with the type the tables declare:

```python
>>> epochs = tables["epochs"]
>>> epochs.dtypes
participant_id           string[python]
session_id               string[python]
timestamp                datetime64[ns]
epoch_length_s                    int64
enmo                            float64
mad                             float64
steps                           float64
hr_avg                          float64
temp_avg                        float64
eda_scl_mean                    float64
eda_valid_fraction              float64
eda_scr_count                   float64
eda_scr_amplitude_sum           float64
bvp_quality_mean                float64
n_valid_minutes                   Int64
wear_flag                       boolean
sleep_stage              string[python]
source                   string[python]
dtype: object
```

Seven types appear in the tables. Each has its own way of showing a missing value, so they are
worth knowing before reading on:

| Type | Holds | A missing value shows as |
|---|---|---|
| `string` | text (pandas prints the type as `string[python]`) | `<NA>` |
| `datetime64[ns]` | a date and time | `NaT` |
| `float64` | a number | `NaN` |
| `Int64`, with a capital | a whole number that may be missing | `<NA>` |
| `boolean` | true or false, and may be missing | `<NA>` |
| `int64` | a whole number | never missing |
| `bool` | true or false | never missing |

Here are four minutes of the first participant, just after the band was taken off on the
afternoon of the recording's second day:

```python
>>> one = epochs[epochs["participant_id"] == "sub-demo-001"].set_index("timestamp")
>>> columns = ["enmo", "temp_avg", "wear_flag", "sleep_stage"]
>>> one.loc["2025-02-04 13:13":"2025-02-04 13:16", columns].round(4)
                       enmo  temp_avg  wear_flag sleep_stage
timestamp
2025-02-04 13:13:00  0.0001   31.5307       True        wake
2025-02-04 13:14:00  0.0001   30.8941       True        wake
2025-02-04 13:15:00  0.0001   30.3145      False        <NA>
2025-02-04 13:16:00  0.0001   29.7791      False        <NA>
```

The band lies still, so the movement (`enmo`) is close to zero, and the skin temperature
(`temp_avg`) falls towards the room's. Wear is judged in blocks of a quarter of an hour, so it is
from 13:15 that the minutes are classified as not worn (`wear_flag` is `False`). Their
`sleep_stage` is then missing, because nobody's sleep can be scored on a band that lies on a
table.

## Three rules for reading every table

Three rules hold in all the tables. Each exists because of a mistake that is easy to make with
wearable data.

### Times are local, with no time zone

A study of daily rhythm asks what people do at 7 in the morning, and that question only has an
answer if 7 means the participant's own morning. Devices do not agree on how they keep time: an E4
stores its clock in UTC, for example. Every time in the canonical tables is therefore the **local
time** the participant's clock showed, stored without a time zone (`datetime64[ns]`, never a
type that carries a time zone). Where a device keeps another clock, its adapter converts it, from
the time zone the study gives for each recording, so that you do not have to.

Two things follow. The hour of a `timestamp` can be used as it is, for every participant, wherever
they live. And the tables cannot tell you the instant in universal time at which something
happened: to line a recording up with an event recorded in UTC, convert the event to the
participant's local time first.

### Missing is not zero

A day the device stayed in a drawer and a day the person did not move both produce no movement,
and an analysis that confuses them finds inactivity where there was only absence. So the tables
do not write a zero for something that was not measured. A column a device does not measure is
empty on every row, and a row is empty in a column whenever the measurement could not be made:
`NaN` or `<NA>`, depending on the type. A zero means that something was measured and found to be
zero. `eda_scr_count` counts the skin conductance responses, the quick rises in skin conductance:
there, zero is a minute in which the signal was read and showed no response, and a missing value
a minute in which it could not be read.

The rule holds inside a recording too. When a research-grade device stops recording for a while
inside a session, the gap is filled with samples of a device lying still, because the method that
finds sleep needs an unbroken signal. The epochs of the gap therefore have rows, classified as not
worn (`wear_flag` is `False`), but the filled samples are not measurements, so they are left out
of `enmo` and `mad`: an epoch filled throughout has both empty, and an epoch the gap covers only in
part has them from the samples the device did record. The
[accelerometer page](../sensors/accelerometer.md) describes the step.

The `sessions` demo was processed from the accelerometer alone, so everything the pulse sensor and
the skin conductance sensor would have filled is empty, as are the two columns no research-grade
device fills in a minute table:

```python
>>> [column for column in epochs.columns if epochs[column].isna().all()]
['steps', 'hr_avg', 'eda_scl_mean', 'eda_valid_fraction', 'eda_scr_count', 'eda_scr_amplitude_sum', 'bvp_quality_mean', 'n_valid_minutes']
```

When you compute with these columns, keep the distinction. pandas leaves missing values out of a
mean or a sum, which is usually what you want; `fillna(0)` turns "not measured" into "measured as
zero", and should be a decision, not a habit. A dataset can also declare, in its
`dataset_description.json`, that a column which is filled should not be used, with the reason; the
[page on the dataset folder](dataset-folder.md#the-studys-description-dataset_descriptionjson)
describes that file.

### Every row says where it came from: `source`

The canonical tables give every study the same format. They do not give every device the same
scale: an E4 and an Axivity do not report the same `enmo` for the same minute of the same person,
because their sensors differ. RISE UP does not *harmonise* values across devices, and this is the
limit of the canonical tables: **a common format, not harmonised values**.

What the tables do instead is keep the origin of every value on its row. Each row of `epochs`,
`intervals` and `daily` carries a `source`: the study's `Acronym` from `dataset_description.json`
and the device model, joined by an underscore, such as `demo_sessions_E4`, or `mystudy_AX6` for a
study called `mystudy` recorded with the Axivity AX6. If one participant's recordings name two
models, the model is left out and the `source` is the acronym alone. The commands for the
research-grade devices let you set it yourself, with `--source`.

```python
>>> epochs["source"].unique().tolist()
['demo_sessions_E4']
```

`source` is never empty, and it is how values from different devices are kept apart: when you
combine studies, compare values within one `source`, or account for `source` in the model.

## The `epochs` table

Most analyses start from how the signals behaved through the day: how much the person moved in
each minute, how fast the pulse was, whether the device was on the wrist. `epochs` holds exactly
that. **One row is one participant's epoch**, and the key is `participant_id` and `timestamp`.
Within a participant, the rows are in time order.

A table holds one epoch length, written on every row as `epoch_length_s`, and a study that has two
lengths has two tables, never mixed. The lengths allowed are 1, 5, 10, 15, 30, 60, 300, 900, 1800
and 3600 seconds. The commands for the research-grade devices compute the epochs from the raw
signal, at 60 seconds by default (`--epoch-length-s`: 1, 5, 10, 15, 30 or 60), and also write a
table averaged to a longer epoch, hourly by default (`--aggregate-to`);
[the longer table](#the-table-at-a-longer-epoch) is described after the columns. A consumer
device's table has the epoch length of what the manufacturer exports, hourly in the `longitudinal`
demo.

An epoch has a row whenever the recording covers it, whether or not the device was worn. Between
two sessions, where there is no recording, there is no row. A gap inside a session is different on
a research-grade device: it is filled, so its epochs have rows, classified as not worn and with no
movement value.

In the table below, a route that is not named under *Filled by* leaves the column empty on every
row, and *Empty when* says when a route that does fill the column leaves a row empty.

| Column | Type | Unit | What it holds | Empty when | Filled by |
|---|---|---|---|---|---|
| `participant_id` | `string` | | The participant, spelled as in the participants file, the file in which the study lists its participants: letters, digits, `.`, `_` and `-`. | never | every route |
| `session_id` | `string` | | The session the epoch was recorded in. | the recording has no session name (an Axivity participant with a single recording, stored without a session folder) | every route |
| `timestamp` | `datetime64[ns]` | local time | The start of the epoch. Epochs are aligned to the clock: a whole number of epochs after midnight. | never | every route |
| `epoch_length_s` | `int64` | seconds | The length of the epoch, the same on every row of a table. | never | every route |
| `enmo` | `float64` | *g* | Movement as ENMO, the *Euclidean norm minus one*: the length of each acceleration sample minus 1 *g*, negative values set to zero, averaged over the epoch. Computed whether or not the device was worn, from the samples the device recorded: samples written to fill a gap in the recording are left out. See the [accelerometer page](../sensors/accelerometer.md). | `enmo` was left out of `--metrics`; every sample of the epoch was written to fill a gap | research-grade devices |
| `mad` | `float64` | *g* | Movement as MAD, the *mean amplitude deviation*: the average distance of each sample's length from the epoch's mean length. Like `enmo`, it leaves out the samples written to fill a gap. See the accelerometer page. | `mad` was left out of `--metrics`; every sample of the epoch was written to fill a gap | research-grade devices |
| `steps` | `float64` | count | The steps the manufacturer counted in the epoch. | the device reported no count for the epoch | consumer |
| `hr_avg` | `float64` | beats per minute | The pulse rate. From a research-grade device: heartbeats are found in the pulse signal, each gives a rate from the time since the beat before it, and the column is the mean of the rates of the beats that fall in the epoch; see the [pulse page](../sensors/pulse.md). From a consumer device: the manufacturer's heart rate, averaged over the epoch. | no heartbeat with a plausible rate (30 to 200 beats per minute, `--hr-range-bpm`) fell in the epoch; the pulse was left out with `--sensors`; on a consumer device, the epoch held no heart-rate reading | E4, EmbracePlus; consumer |
| `temp_avg` | `float64` | °C | The mean of the epoch's temperature samples that lie in the device's plausible range: 25 to 40 °C for the skin temperature of an E4 or an EmbracePlus, 10 to 45 °C for an Axivity's own. See [below](#two-temperatures-in-one-column) and the [temperature page](../sensors/temperature.md). | fewer than half of the epoch's samples lie in that range, as on an E4 or an EmbracePlus off the wrist once it reads below 25 °C | Axivity (the device's own temperature); E4, EmbracePlus (skin temperature) |
| `eda_scl_mean` | `float64` | µS | The skin conductance level: the mean of the epoch's valid skin conductance samples. The [skin conductance page](../sensors/skin-conductance.md) says what makes a sample valid. | fewer than half of the epoch's samples are valid, or the epoch held none | E4, EmbracePlus |
| `eda_valid_fraction` | `float64` | 0 to 1 | The share of the epoch's skin conductance samples that are valid. It is 0 when the epoch held samples and none was valid. | the epoch held no sample | E4, EmbracePlus |
| `eda_scr_count` | `float64` | count | The skin conductance responses, the quick rises in skin conductance, whose peak falls in the epoch. Zero means the signal was analysed and held none. | no valid stretch of signal covered the epoch | E4, EmbracePlus |
| `eda_scr_amplitude_sum` | `float64` | µS | The sum of the amplitudes of those responses. | no valid stretch of signal covered the epoch | E4, EmbracePlus |
| `bvp_quality_mean` | `float64` | index, at most 1 | The quality of the pulse signal: how closely each pulse wave matches the session's own average wave (1 for a perfect match), averaged over the epoch. It ranks the epochs of one session and is meant for filtering `hr_avg`; it does not compare sessions or devices. See the pulse page. | no pulse wave was detected in the epoch; the quality check was skipped (`--no-bvp-quality`) | E4, EmbracePlus |
| `n_valid_minutes` | `Int64` | minutes | The minutes of the epoch that carried usable data: the amount behind a `wear_flag` judged from coverage. In a research-grade device's table at a longer epoch: the minutes worn. From a consumer device: the minutes with a heart-rate reading. | always, in a research-grade device's table at the epoch length computed from the raw signal; on a consumer tracker with no heart-rate sensor | research-grade devices, at a longer epoch only; consumer |
| `wear_flag` | `boolean` | | Whether the device was worn. It has [three states](#the-three-states-of-wear_flag), and its rule differs by route. | wear could not be judged | every route |
| `sleep_stage` | `string` | | `asleep` or `awake_in_spt` (awake within the night's sleep period) for an epoch inside a night's sleep period, `wake` for any other. See the accelerometer page. | the epoch was not worn; the session was too short for any search for sleep (none of its noon-to-noon stretches reaches 6 hours) | research-grade devices, at the epoch length computed from the raw signal |
| `source` | `string` | | The study and the device, as [above](#every-row-says-where-it-came-from-source). | never | every route |

With your own tables, the four columns marked *never* are the ones every row needs: without them
a row cannot be placed in time or traced to its origin.

### The three states of `wear_flag`

A device on a table records a person lying perfectly still, so nothing in `epochs` can be
interpreted without knowing whether the device was worn. `wear_flag` says so, and it has three
states, not two, because "not worn" and "we cannot tell" are different facts:

| Value | Means |
|---|---|
| `True` | there is evidence the device was worn |
| `False` | there is evidence the device was not worn |
| `<NA>` | nothing shows either way |

What counts as evidence depends on the route. A research-grade device's wear is judged from
movement, by the non-wear step of the [accelerometer pipeline](../sensors/accelerometer.md), and an
epoch is worn only if all its samples are; this route always reaches a verdict, so its `wear_flag`
is never `<NA>`. A consumer device has no movement signal to judge from, so wear is judged from how
much data the epoch carries: an hour is worn when enough of its minutes hold a heart-rate reading
(20 of 60 by default), not worn when fewer do, and `<NA>` when the tracker has no heart-rate sensor
at all. The rule is
[`riseup.preprocessing.wear_from_coverage`](../../reference/api/wear_from_coverage.md), and the
[page on consumer devices](../devices/consumer.md#wear-judged-from-coverage) explains it.

The `longitudinal` demo, four invented people wearing a consumer wristband for 24 weeks, shows all
three states, because two of its people have a tracker without a heart-rate sensor:

```python
>>> wristband = read_canonical_tables("riseup-demo-longitudinal")["epochs"]
>>> wristband["wear_flag"].value_counts(dropna=False)
wear_flag
<NA>     8026
True     6796
False    1229
Name: count, dtype: Int64
```

When you use the flag, **say what `<NA>` should count as**; do not leave it to pandas. There are
two honest readings. Counting it as not worn gives a lower bound, the share of hours shown to be
worn:

```python
>>> round(float(wristband["wear_flag"].fillna(False).mean()), 3)
0.423
```

Leaving it out gives the share of worn hours among the hours in which wear could be judged:

```python
>>> round(float(wristband["wear_flag"].mean()), 3)
0.847
```

Counting `<NA>` as worn is almost never right: it would call a tracker that says nothing about
wear always worn.

### Two temperatures in one column

`temp_avg` holds two different physical quantities, and the device tells them apart: an Axivity
measures the temperature inside its own case, while the E4 and the EmbracePlus measure the
temperature of the skin under the band. It is also **not masked by wear**: an epoch in which the
device was off can still have a `temp_avg`, which then reads the room and not the body (on the E4
and the EmbracePlus, until the band reads below 25 °C), as the four minutes in
[A first look](#a-first-look) show. The [temperature page](../sensors/temperature.md)
explains both points and what they mean for an analysis.

### The table at a longer epoch

Many analyses need hours, not minutes, and averaging minutes yourself raises a question each time:
should an hour in which the device was worn for ten minutes count? The table at a longer epoch
answers it once, the same way for every study. The commands for the research-grade devices write
it beside the first one (`--aggregate-to`, 3600 seconds by default, `off` for none), with
[`riseup.preprocessing.aggregate_epochs`](../../reference/api/aggregate_epochs.md). It has the same
columns, and each is computed from the shorter epochs that fall in the longer one:

| Column | In the table at a longer epoch |
|---|---|
| `enmo`, `hr_avg`, `eda_scl_mean` | the mean over the worn epochs only; empty if none was worn |
| `temp_avg`, `eda_valid_fraction`, `bvp_quality_mean` | the mean over every epoch that has a value |
| `steps`, `eda_scr_count`, `eda_scr_amplitude_sum` | the sum; empty if no epoch had a value |
| `mad` | always empty: it measures deviation about each short epoch's own mean, so its average would describe the short epochs, not the long one |
| `n_valid_minutes` | the minutes worn; `<NA>` if the wear of every epoch in it is unknown |
| `wear_flag` | `True` when the minutes worn reach a share of the epoch (`--min-wear-fraction-per-hour`, half by default), `False` when they fall short, `<NA>` if the wear of every epoch in it is unknown |
| `sleep_stage` | always empty: a night's sleep is in `intervals` |
| `session_id` | the session, or empty if the epochs came from two sessions |

A research-grade device's epochs always have a known wear, so its table at a longer epoch has no
`<NA>` wear either. In a table of your own, an epoch of unknown wear adds no minutes worn, and an
hour in which every epoch's wear is unknown keeps `<NA>` wear: it is never read as an hour not
worn.

An hour that the recording only partly covers, at the start or end of a session, keeps its row, and
its `n_valid_minutes` shows how much of it was worn. Here are four hours of the afternoon on which
the first participant took the band off:

```python
>>> hourly = read_canonical_tables("riseup-demo-sessions", epoch_length_s=3600)["epochs"]
>>> columns = ["timestamp", "enmo", "mad", "n_valid_minutes", "wear_flag"]
>>> hourly.loc[16:19, columns].round(4)
             timestamp    enmo  mad  n_valid_minutes  wear_flag
16 2025-02-04 12:00:00  0.0146  NaN               60       True
17 2025-02-04 13:00:00  0.0085  NaN               15      False
18 2025-02-04 14:00:00     NaN  NaN                0      False
19 2025-02-04 15:00:00  0.0001  NaN               45       True
```

The hour from 13:00 was worn for 15 minutes, too few for the hour to count as worn, and its `enmo`
is the mean of those 15 minutes. The hour from 14:00 was not worn at all, so its `enmo` is empty
and not zero. The hour from 15:00 counts as worn although it shows almost no movement: the band
was still off, and the non-wear rule reads the last 45 to 60 minutes of a period off the wrist as
worn, as the [accelerometer page](../sensors/accelerometer.md#non-wear) explains.

## The `coverage` table

A stretch of time with no rows in `epochs` has two possible meanings: the participant was between
two sessions and was not being recorded at all, or, in a consumer device's data or your own
tables, nothing was reported for a while. And a day at the start of a session holds only its
evening. To use a day you need to know how much of it the recording covers, and
`coverage` records that: **one row for each participant, session and calendar day on which that
session has at least one epoch**. The key is `participant_id` and `first_epoch`, and the rows are
in time order within a participant.

RISE UP always computes `coverage` from `epochs`, on every route, and never accepts one from you,
so the two cannot disagree. There is one `coverage` table for each `epochs` table, at the same
epoch length. It has no `source` column. An epoch counts here whatever its values: an epoch the
device recorded while lying on a table is still data.

| Column | Type | Unit | What it holds | Empty when | Filled by |
|---|---|---|---|---|---|
| `participant_id` | `string` | | The participant. | never | every route |
| `session_id` | `string` | | The session. | the epochs have no session name; they then count as one session | every route |
| `date` | `datetime64[ns]` | local date | The calendar day, as its midnight. | never | every route |
| `first_epoch` | `datetime64[ns]` | local time | The start of the session's first epoch on that day. | never | every route |
| `last_epoch_end` | `datetime64[ns]` | local time | The end of the session's last epoch on that day: its start plus the epoch length. It is the next day's midnight when the data run to the end of the day. | never | every route |
| `n_epochs` | `int64` | count | The epochs the session has on that day. Fewer than fit between the two times when there is a gap inside the day. | never | every route |
| `epoch_length_s` | `int64` | seconds | The epoch length of the `epochs` table this one was computed from. | never | every route |

The first participant of the `sessions` demo was recorded from 8 pm on a Monday to 1 pm on the
Wednesday:

```python
>>> coverage = tables["coverage"]
>>> first = coverage[coverage["participant_id"] == "sub-demo-001"]
>>> first[["date", "first_epoch", "last_epoch_end", "n_epochs"]]
        date         first_epoch      last_epoch_end  n_epochs
0 2025-02-03 2025-02-03 20:00:00 2025-02-04 00:00:00       240
1 2025-02-04 2025-02-04 00:00:00 2025-02-05 00:00:00      1440
2 2025-02-05 2025-02-05 00:00:00 2025-02-05 13:00:00       780
```

A day is recorded from end to end when its `first_epoch` is its own midnight and its
`last_epoch_end` the next. The table does not store that as a column, because it follows from the
two times:

```python
>>> import pandas as pd
>>> next_midnight = coverage["date"] + pd.Timedelta(1, "D")
>>> whole = (coverage["first_epoch"] == coverage["date"]) & (coverage["last_epoch_end"] == next_midnight)
>>> coverage.loc[whole, ["participant_id", "date"]]
   participant_id       date
1    sub-demo-001 2025-02-04
4    sub-demo-002 2025-02-05
7    sub-demo-003 2025-02-06
10   sub-demo-004 2025-02-10
```

## The `intervals` table

Sleep is a fact about a night, not about a minute: when it began, when it ended, how much of it
was spent asleep. `intervals` holds **one row for each participant and night that has a sleep
period**. The key is `participant_id` and `night_date`. A night for which no sleep period was
found has no row, so the absence of a row is itself the information; no night is filled in.

On a research-grade device the sleep period is found from movement and each minute inside it is
scored asleep or awake, as the [accelerometer page](../sensors/accelerometer.md) describes. On a
consumer device the night is the manufacturer's, taken as it was exported; the
[page on consumer devices](../devices/consumer.md#the-manufacturers-sleep-as-exported) says how.
Nights are never dropped for being doubtful: they are flagged, in `night_qc_flags`, and what to
exclude is your choice.

A night is dated by the day on which it begins in the evening: on a research-grade device, by the
noon that starts the 24 hours in which its sleep period is searched for. A sleep that begins at
00:14 on Tuesday therefore belongs to Monday's night, as the first row shows:

```python
>>> nights = tables["intervals"]
>>> nights[["participant_id", "night_date", "sleep_onset", "TST", "night_qc_pass"]].head(3)
  participant_id night_date         sleep_onset    TST  night_qc_pass
0   sub-demo-001 2025-02-03 2025-02-04 00:14:15  437.0           True
1   sub-demo-001 2025-02-04 2025-02-04 23:29:15  501.0           True
2   sub-demo-002 2025-02-04 2025-02-05 01:39:15  467.0           True
```

The second and third rows have the same `night_date` and belong to two participants: the key is
the participant and the night together.

The columns come in three groups, after the night's identifiers.

The first group is the night's sleep, and it holds two sets of measures that answer different
needs. `TST`, `WASO`, `sleep_latency` and `sleep_efficiency` are the values the sleep method
reports: on a research-grade device, those of
[scikit-digital-health](https://github.com/pfizer-opensource/scikit-digital-health), the library
that finds the sleep period. The four columns ending in `_epoch` are counted from the `sleep_stage`
of `epochs`, over every epoch that overlaps the sleep period, and they differ from the first set in
two ways. An epoch that was not worn has no `sleep_stage` and is not counted, so these are the
columns that notice a band taken off in the middle of the night; `coverage_fraction` says how much
of the night was worn. And on a night worn throughout, the two sets can still differ by a minute or more:
the epochs in which the sleep period begins and ends are counted whole. Wake after sleep onset is
counted the same way in both: `WASO_epoch`, like `WASO`, counts only the time awake between the
first and the last epoch asleep, so the time it took to fall asleep and the time after the final
awakening are left out. On the first participant's second night, three minutes passed before sleep
began; neither `WASO` nor `WASO_epoch` counts them, and `TST_epoch` holds the extra minute:

```python
>>> nights.loc[[1], ["TST", "TST_epoch", "WASO", "WASO_epoch", "sleep_latency"]]
     TST  TST_epoch  WASO  WASO_epoch  sleep_latency
1  501.0      502.0  21.0        21.0            3.0
```

The second group is the two columns of [the night checks](#the-night-checks).

The third group, the seven columns beginning with `prv_`, describes *pulse-rate variability*: how
much the time between heartbeats varies, measured from the pulse wave at the wrist. The sleep
period is cut into *windows* of equal length, a window is valid when its signal is good enough,
and the variability is computed in each valid window. The pulse is not analysed for a night when
the device has no pulse sensor, when the pulse was left out with `--sensors`, or with `--no-prv`.
With `--no-bvp-quality` the variability is empty too, unless `--prv-min-window-quality` is 0,
because a window is valid only when its quality is known.

| Column | Type | Unit | What it holds | Empty when | Filled by |
|---|---|---|---|---|---|
| `participant_id` | `string` | | The participant. | never | every route |
| `session_id` | `string` | | The session the night was recorded in. | the recording has no session name | every route |
| `night_date` | `datetime64[ns]` | local date | The night, as the midnight of the day on which it begins in the evening. | never | every route |
| `sleep_onset` | `datetime64[ns]` | local time | The start of the sleep period. | never | research-grade devices; consumer |
| `wake_time` | `datetime64[ns]` | local time | The end of the sleep period. The night ends at waking: an epoch that starts exactly at this time is not part of it. | never | research-grade devices; consumer |
| `TST` | `float64` | minutes | Total sleep time: the minutes asleep within the sleep period. | never | research-grade devices; consumer |
| `WASO` | `float64` | minutes | Wake after sleep onset: the minutes awake during the night's sleep. On a research-grade device, those between the first and the last minute asleep: the time awake before the first and after the last is not counted. | on a research-grade device, no minute of the sleep period was scored asleep | research-grade devices; consumer |
| `sleep_efficiency` | `float64` | per cent | The share of the sleep period spent asleep. It is not the share of the time in bed, so it sits close to 100. | never | research-grade devices; consumer |
| `sleep_latency` | `float64` | minutes | The time from the start of the sleep period to the first minute asleep. | no minute of the sleep period was scored asleep | research-grade devices |
| `midpoint` | `datetime64[ns]` | local time | The middle of the sleep period: halfway between `sleep_onset` and `wake_time`. | never | research-grade devices; consumer |
| `coverage_fraction` | `float64` | 0 to 1 | The share of the sleep period's epochs in which the device was worn. | never | research-grade devices |
| `TST_epoch` | `float64` | minutes | Total sleep time counted from `epochs`: the epochs overlapping the sleep period whose `sleep_stage` is `asleep`. Unlike `TST`, it leaves out epochs that were not worn, and it counts whole the epochs in which the sleep period begins and ends. | never | research-grade devices |
| `WASO_epoch` | `float64` | minutes | Wake after sleep onset counted from `epochs`: the epochs overlapping the sleep period whose `sleep_stage` is `awake_in_spt` and that lie between the first and the last epoch that is `asleep`. Like `WASO`, it leaves out the time awake before the first epoch asleep and after the last; unlike `WASO`, it leaves out epochs that were not worn. | no epoch of the sleep period is `asleep` | research-grade devices |
| `sleep_latency_epoch` | `float64` | minutes | The time from the start of the epoch in which the sleep period begins to the first epoch that is `asleep`. | no epoch of the sleep period is `asleep` | research-grade devices |
| `sleep_efficiency_epoch` | `float64` | per cent | `TST_epoch` as a share of all the sleep period's epochs, so that an epoch not worn counts against it. | never | research-grade devices |
| `night_qc_pass` | `bool` | | Whether the night passed every check: `True` when `night_qc_flags` is empty. | never | research-grade devices; consumer |
| `night_qc_flags` | `string` | | The codes of the checks the night failed, separated by commas. A night that failed none holds `""`, the empty text, not a missing value. | never | research-grade devices; consumer |
| `source` | `string` | | The study and the device. | never | every route |
| `prv_rmssd_mean` | `float64` | ms | Night-time pulse-rate variability as RMSSD, the root mean square of the differences between successive beat-to-beat intervals: computed in each valid window of the sleep period, then averaged over those windows. See the [pulse page](../sensors/pulse.md). | the night has no valid window | E4, EmbracePlus |
| `prv_rmssd_sd` | `float64` | ms | The standard deviation of the RMSSD across the valid windows. | the night has fewer than two valid windows | E4, EmbracePlus |
| `prv_sdnn_mean` | `float64` | ms | Night-time pulse-rate variability as SDNN, the standard deviation of the beat-to-beat intervals: computed in each valid window, then averaged over those windows. | the night has no valid window | E4, EmbracePlus |
| `prv_sdnn_sd` | `float64` | ms | The standard deviation of the SDNN across the valid windows. | the night has fewer than two valid windows | E4, EmbracePlus |
| `prv_n_windows_valid` | `Int64` | count | The windows of the night that passed the quality rules. Zero means the pulse was analysed and no window was good enough. | the pulse was not analysed for the night | E4, EmbracePlus |
| `prv_n_windows_total` | `Int64` | count | The windows the sleep period holds. | the pulse was not analysed for the night | E4, EmbracePlus |
| `prv_window_length_s` | `Int64` | seconds | The length of each window (`--prv-window-length-s`, 300 by default). | the pulse was not analysed for the night | E4, EmbracePlus |

### The night checks

`night_qc_flags` lists what is doubtful about a night, so that you can decide what to exclude;
nothing is corrected and no row is removed. Each check has a code:

| Code | The night is flagged when |
|---|---|
| `TSO_TOO_SHORT` | the sleep period is shorter than 3 hours |
| `TSO_TOO_LONG` | the sleep period is longer than 12 hours |
| `LOW_COVERAGE` | `coverage_fraction` is below 0.75: the device was worn for less than three quarters of the sleep period |
| `TOO_FEW_VALID_HOURS` | the night's day, the 24 hours from noon to noon that it lies in, holds fewer than 16 valid hours |
| `SLEEP_AT_RECORDING_EDGE` | the sleep period starts at the first data of the recording, or ends at its last |
| `EFFICIENCY_OUT_OF_RANGE` | `sleep_efficiency` is below 0 or above 100 |
| `TST_EXCEEDS_TSO` | `TST` is longer than the sleep period by more than a minute |
| `TST_WASO_EXCEEDS_TSO` | `TST` and `WASO` together are longer than the sleep period by more than a minute |
| `NEGATIVE_WASO` | `WASO` is negative |
| `NEGATIVE_LATENCY` | `sleep_latency` is negative |

In the codes, TSO stands for the sleep period (the *total sleep opportunity*). The first five
describe the recording. The last five are impossible values: they point to a fault in the data or
in the software, not to an unusual night, and should never appear. A value that is missing is
never flagged: a consumer night, which has no `coverage_fraction`, cannot fail the check on it.

`TOO_FEW_VALID_HOURS` and `SLEEP_AT_RECORDING_EDGE` find the nights that a recording cut short.
They matter because sleep is found by comparing the quiet part of a day with the rest of it, and
because a night recorded in part has a length nobody knows. They are checked on research-grade
devices only, where RISE UP finds the sleep itself, and they treat the first night of a recording
like its last:

- An hour is *valid* when the device was recording and worn, and the hours need not follow one
  another. The 16 is the default of the R package GGIR for a night. Take a device handed back at
  08:00, an hour after its wearer woke: the night's day holds 20 hours of recording, so the night
  passes if at least 16 of them were worn. Had the recording begun at 22:00 the evening before,
  there would be 10, and the night would fail.
- Sleep at the edge means that the person was already asleep when the recording began, or still
  asleep when it stopped. The method that finds the sleep period looks at five minutes of movement
  at a time and dates what it sees at their middle, so the nearest it can place a sleep period to
  either edge is about two and a half minutes, and a night that near is flagged.

Sessions that follow each other without a gap count as one recording. A table built by an earlier
version of RISE UP can hold the code `TRUNCATED_DAY_WINDOW` instead, raised for every night whose
session stopped before the next noon, however long before that the person had woken. Build the
tables again to have its nights judged as above.

The sessions of the `sessions` demo start at 20:00, so the first night of each person has exactly 16
hours up to the next noon, all of them worn. All eight nights pass:

```python
>>> nights["night_qc_flags"].unique().tolist()
['']
```

## The `daily` table

Almost every analysis of wearable data begins by deciding which days count: a day on which the
device was worn for three hours says little about the day. `daily` makes that decision explicit
and repeatable, with the thresholds it used written on every row. **One row is one participant's
calendar day**, and the key is `participant_id` and `date`, in time order within a participant.
RISE UP computes it from `epochs` with
[`riseup.preprocessing.build_daily_table`](../../reference/api/build_daily_table.md): on a
research-grade device from the table at the epoch length computed from the raw signal, and in the
`longitudinal` demo from the hourly table.

Which days have a row needs care. Take a participant's whole recording, all sessions together:
the rows cover the calendar days between its first midnight and its last, so the partly recorded
days at its two ends have no row. Inside that range, a day in the middle of which a session begins
or ends has no row either, since a partly recorded day cannot be judged by its hours of wear; two
sessions that follow each other without a gap count as one. Every other day in the range has a
row, and that includes a day with no recording at all, between two sessions for example: its row
has no wear and `is_valid_day` `False`. A participant's first row is therefore not always a day
that was recorded. A day with no recording keeps its row so that an analysis over a run of days
sees the gap as days without data, not as days that do not exist. Its wear is 0 hours, so the
hours of wear a valid day needs (`--min-valid-hours-per-day`) must be at least 1: at 0 that day
would count as valid, and 0 or below is refused. It must also be a whole number of hours and at
most 24, since above 24 no day could be valid. So `daily` tells you which days count, and
[`coverage`](#the-coverage-table) tells you which days have data. A row of `daily` belongs to the
epochs of the same participant whose `timestamp` falls on its `date`.

| Column | Type | Unit | What it holds | Empty when | Filled by |
|---|---|---|---|---|---|
| `participant_id` | `string` | | The participant. | never | every route |
| `session_id` | `string` | | The session the day's epochs belong to. | the day's epochs come from two sessions; the day has no epochs; the recording has no session name | every route |
| `date` | `datetime64[ns]` | local date | The calendar day, as its midnight. | never | every route |
| `steps_total` | `float64` | count | The sum of `steps` over every epoch of the day, worn or not. | no epoch of the day has a step count | consumer |
| `wear_minutes` | `float64` | minutes | The wear time: the day's epochs whose `wear_flag` is `True`, times the epoch length. An epoch whose wear is `<NA>` adds nothing. Computed from hourly epochs, each worn hour counts 60 minutes. | never | every route |
| `resting_hr` | `float64` | beats per minute | Reserved for a resting heart rate. No route fills it yet. | always | no route |
| `n_valid_hours` | `Int64` | count | The hours of the day, of 24, in which the device was worn for at least a set share of the epochs whose wear is known (`min_wear_fraction_per_hour`). | never | every route |
| `is_valid_day` | `bool` | | Whether the day counts: `True` when `wear_minutes` is at least 60 times `min_valid_hours_per_day`. | never | every route |
| `min_wear_fraction_per_hour` | `float64` | 0 to 1 | The threshold used for `n_valid_hours` (`--min-wear-fraction-per-hour`, 0.5 by default). | never | every route |
| `min_valid_hours_per_day` | `Int64` | hours | The threshold used for `is_valid_day` (`--min-valid-hours-per-day`, 16 by default, a whole number from 1 to 24). | never | every route |
| `source` | `string` | | The study and the device. | never | every route |

The default of 16 hours of wear for a valid day is that of GGIR, the reference implementation for
accelerometer data ([Migueles et al. 2019](https://doi.org/10.1123/jmpb.2018-0063)): the default
of its `includedaycrit` argument, as
[GGIR's documentation of its parameters](https://wadpac.github.io/GGIR/articles/GGIRParameters.html#includedaycrit)
gives it (version 3.4-0). Each person of the `sessions` demo has one day recorded from end to end, and
it is valid:

```python
>>> tables["daily"][["participant_id", "date", "wear_minutes", "n_valid_hours", "is_valid_day"]]
  participant_id       date  wear_minutes  n_valid_hours  is_valid_day
0   sub-demo-001 2025-02-04        1320.0             22          True
1   sub-demo-002 2025-02-05        1305.0             22          True
2   sub-demo-003 2025-02-06        1320.0             23          True
3   sub-demo-004 2025-02-10        1320.0             23          True
```

Where wear could not be judged, the wear columns are a **lower bound**. `wear_minutes` counts only
the epochs shown to be worn, so on a tracker with no heart-rate sensor it is 0 and `is_valid_day`
is `False` on every day: that means "not shown to be valid", not "shown to be invalid". The two
people of the `longitudinal` demo whose tracker has no heart-rate sensor have no valid day, though
their steps were counted every day:

```python
>>> days = read_canonical_tables("riseup-demo-longitudinal")["daily"]
>>> days.groupby("participant_id")["is_valid_day"].mean().round(2)
participant_id
demo-001    0.00
demo-002    0.98
demo-003    0.71
demo-004    0.00
Name: is_valid_day, dtype: float64
```

`steps_total` does not depend on wear, so for such people a rule based on steps can be built from
it.

## The `sessions` table

The session names in the canonical tables are usually the ones in the participants file: a row of
that file with `session_id` `ses-01` describes the session called `ses-01` in the tables. Sometimes
they are not. The first of the
[two EmbracePlus commands](../devices/eplus.md#why-there-are-two-commands), for example, finds the
sessions in the recordings themselves, while the participants file it reads has one row for each of
a participant's visits to the study. Something then has to say which row of the participants file
describes each session, and that is the `sessions` table: **one row for each participant and session
of the tables**, with the key `participant_id` and `session_id`.

It is optional. A dataset folder holds it only when its sessions are not the participants file's
own, and a folder without it is read the simple way, by matching `session_id`. Among the devices of
this release the [EmbracePlus command](../../reference/commands/eplus.md) writes it, as the
[EmbracePlus page](../devices/eplus.md#what-you-get) describes; you can supply one with your own
tables if they are in the same situation. It is read when labels are built from the participants
file and when the folder is checked, never by a model. `read_canonical_tables` returns it only when
you ask for it by name, with `tables=["sessions"]`.

| Column | Type | Unit | What it holds | Empty when | Filled by |
|---|---|---|---|---|---|
| `participant_id` | `string` | | The participant. | never | EmbracePlus; your own tables |
| `session_id` | `string` | | The session, as it is named in `epochs` and `coverage`. | never | EmbracePlus; your own tables |
| `participants_session_id` | `string` | | The `session_id` of the row of the participants file that describes this session. | the participants file has no `session_id` column | EmbracePlus; your own tables |
| `participants_timestamp` | `datetime64[ns]` | date and time | The `timestamp` of that row of the participants file. | the participants file has no `timestamp` column | EmbracePlus; your own tables |

Every session in `coverage` must be listed, no other session may be, and each row must point to
exactly one row of the participants file.

## Where the tables are on disk

The tables are files under `wearables/` in the dataset folder, in the format the folder declares in
`dataset_description.json` (parquet here). This is the `sessions` demo after its command has run:

```text
riseup-demo-sessions/wearables/
├── _BUILD.json                          the build record
├── epochs/
│   ├── epoch_60s.parquet                epochs, one table per epoch length
│   └── epoch_3600s.parquet
├── coverage/
│   ├── coverage_60s.parquet             coverage, one table per epochs table
│   └── coverage_3600s.parquet
├── intervals.parquet
├── daily.parquet
└── qc/                                  the quality records
    ├── e4_session_reconciliation.json
    ├── sub-demo-001_qc_summary.json
    └── …
```

`epochs` and `coverage` have a folder each, because there is **one table of each per epoch
length**, with the length in the file's name; `intervals` and `daily` exist once. The optional
`sessions` table would be `wearables/sessions.parquet`. A table can also be stored as a folder of
the same name holding one file per batch of participants, which is how a table too large for
memory is written; `read_canonical_tables` reads both forms the same way, so you do not need to
know which you have. Parquet keeps every column's type exactly. The
[page on the dataset folder](dataset-folder.md) describes everything else the folder holds.

Every table is checked before it is written, and a table you bring is checked the same way: its
columns and their types, that no two rows share a key and, in `epochs`, `coverage` and `daily`,
that each participant's rows are in time order. A table that fails is refused, with the reason,
and never repaired. The checks are the functions
[`riseup.preprocessing.assert_canonical_epochs`, `assert_canonical_intervals`,
`assert_canonical_daily` and `assert_canonical_sessions`](../../reference/api/assert_canonical.md),
and [`python -m riseup.run.check_tables`](../../reference/commands/check_tables.md) runs them on a
whole folder.

## The build record

Months after a study was processed, someone will ask how: at what epoch length, with which rule
for a valid day, with which version of the software. The answer is in the **build record**,
`wearables/_BUILD.json`, which every command that builds the tables writes beside them. A *build*
is one making of a folder's canonical tables, from start to finish.

```python
>>> import json
>>> from pathlib import Path
>>> record = json.loads(Path("riseup-demo-sessions/wearables/_BUILD.json").read_text())
>>> sorted(record)
['build_id', 'command', 'commit', 'complete', 'device_sampling_rates_hz', 'fingerprint', 'finished_utc', 'participants_refused', 'participants_without_sensors', 'runner', 'sampling_rates_hz', 'settings', 'software', 'started_utc', 'unhashed']
>>> record["command"]
'python -m riseup.run.e4 --data-root riseup-demo-sessions --sensors accelerometer'
>>> record["runner"], record["complete"], record["participants_refused"], record["participants_without_sensors"]
('e4', True, [], {})
```

| Field | Holds |
|---|---|
| `build_id` | an identifier made anew for each build, and kept when an interrupted build is resumed |
| `started_utc`, `finished_utc` | when the build began and when it finished, in UTC; `finished_utc` is empty until it has |
| `complete` | whether the build finished |
| `command` | the command that was run |
| `runner` | which command built the tables: `e4`, `axivity`, `eplus` or `demo` |
| `settings` | the options the build was run with, each under its name with underscores (`--epoch-length-s` is `epoch_length_s`), including those left at their default. The options that only say where the data is and what to do this time, such as `--data-root`, `--overwrite` and `--dry-run`, are left out, and so are those of the windowed features, which the feature folder records. The options that say who is processed and how, such as `--participants` and `--workers`, are kept, and named under `unhashed`. A research-grade device's build adds what no option sets: the device, the fixed settings of its calibration (`calibration_gravity_band_g`, `calibration_max_gain_difference`, `calibration_min_fit_hours` and `calibration_apply_fit_above_target`, described on the [accelerometer page](../sensors/accelerometer.md#calibration)), and the temperature settings (below) |
| `sampling_rates_hz` | for a research-grade device's finished build, the sampling rate each sensor's signal was processed at, in Hz, and for skin conductance and the pulse the rate the device records them at: every rate among its sessions, from the lowest (below for the accelerometer under each `--resample-hz`). Absent until the build has finished, and from the other builds |
| `device_sampling_rates_hz` | beside it, the sampling rate the device was set to record each sensor at, in Hz, whatever `--resample-hz` says: every rate among its sessions, from the lowest. Absent when `sampling_rates_hz` is |
| `participants_refused` | for a research-grade device's build, every participant it left out by rule, each with the reason (`participant_id` and `reason`), sorted by participant. It holds those of every run of a build that was stopped and then resumed, and is written as each batch of participants is, so it is there before the build has finished. An empty list when none was refused; absent from the other builds |
| `participants_without_sensors` | for a research-grade device's build, the participants it built without a sensor it was asked for, by sensor (`eda` for skin conductance, `bvp` for the pulse): under `every_session`, those none of whose sessions held a sample of it, and under `some_sessions`, those some of whose sessions held none, each list sorted. Their tables hold every other signal; the sensor's columns are empty for the sessions without it, and each participant's quality record says which sessions those are, and why. Kept, like `participants_refused`, in every run of a build that was stopped and then resumed, and written as each batch is. Empty (`{}`) when every participant had every sensor in every session, as in a build of movement alone; absent from the other builds |
| `unhashed` | the names of the settings that do not change what a row holds: which participants are processed, how many at a time and on how many processes (`participants` or `subjects`, `batch_size` and `workers`) |
| `software` | the versions of RISE UP, scikit-digital-health, NeuroKit2, NumPy, pandas, SciPy, PyArrow and Python |
| `commit` | the commit of RISE UP's source code, when RISE UP is run from a copy of its repository, ending in `-dirty` when a file of that commit had been changed and the change not committed; otherwise empty |
| `resumed` | for a build that was interrupted and then resumed, one entry per resume, oldest first, each with two fields: `commit`, the commit of the RISE UP that resumed it, recorded as the `commit` above is (so empty when RISE UP is not run from a copy of its repository), and `utc`, when it was resumed, in UTC. The `commit` above stays the one the build was started with, so together they say which code started the build and which code resumed it. An entry is added for every run of the build's command that resumed it, whether or not that run then wrote a table; a command that adds to an unfinished build without resuming it, such as `riseup.run.coverage` deriving the coverage table, adds none. Absent from a build that was never resumed, and from a build resumed only by a release that did not record resumes |
| `fingerprint` | a short code computed from the command that built the tables (`runner`), the settings that decide the values, and the versions of RISE UP and scikit-digital-health, and, for the E4 and EmbracePlus, NeuroKit2, which processes their skin conductance and pulse: two builds with the same fingerprint were made the same way |

The settings are what a methods section needs: the values that go into the paragraphs the sensor
pages offer are read from here. The bounds of the night checks are not options and are written
elsewhere, in each participant's quality record, described in the next section.

```python
>>> names = ["epoch_length_s", "aggregate_to", "min_wear_fraction_per_hour", "min_valid_hours_per_day"]
>>> {name: record["settings"][name] for name in names}
{'epoch_length_s': 60, 'aggregate_to': '3600', 'min_wear_fraction_per_hour': 0.5, 'min_valid_hours_per_day': 16}
>>> sorted(record["software"])
['neurokit2', 'numpy', 'pandas', 'pyarrow', 'python', 'riseup', 'scikit-digital-health', 'scipy']
```

A research-grade device's build also records its device, the temperature settings and the sampling
rates. `device` is the device as RISE UP's adapter for it names it. `temp_avg_range_c` is the range
of temperatures an epoch's mean `temp_avg` averages: 25 to 40 °C on a device that measures the
skin, 10 to 45 °C on one that measures its own temperature. `min_temperature_coverage` is the share
of an epoch's samples that must lie in that range for its mean to be kept.
`raw_signal_temperature_range_c` is the range the quality check counts readings outside of, as a
sign of a faulty sensor, on every device. The demo above was built from movement alone, so it has
the accelerometer's rate only:

```python
>>> names = ["device", "temp_avg_range_c", "min_temperature_coverage", "raw_signal_temperature_range_c"]
>>> {name: record["settings"][name] for name in names}
{'device': 'Empatica E4', 'temp_avg_range_c': [25.0, 40.0], 'min_temperature_coverage': 0.5, 'raw_signal_temperature_range_c': [10.0, 45.0]}
>>> record["sampling_rates_hz"], record["device_sampling_rates_hz"]
({'accelerometer': [32.0]}, {'accelerometer': [32.0]})
```

The two keys differ only for the accelerometer, and only when `--resample-hz` is a number. Under
the default, `nominal`, each session's signal is placed on a regular clock at the rate the device
was set to, so both keys hold that rate. Under a number, say `50`, the signal is placed on a 50 Hz
clock: `sampling_rates_hz` holds 50 and `device_sampling_rates_hz` the device's rate, which a
methods section reports with it. Under `off` the signal is processed at the times it was recorded,
with no regular clock, so both hold the device's rate. Skin conductance's (`eda`) and the pulse's
(`bvp`) are the rates the device records them at, in both keys. Each session's own rates are in the
quality records described below: `fs`, the regular clock's rate (empty under `off`), and
`device_fs`, the device's. Neither key changes the `fingerprint`: they are results of the build,
not settings.

The record has three more uses. An interrupted build that is resumed with different settings is
refused, because finishing it would mix two builds in one set of tables; the `fingerprint` is what
is compared. What is computed from the tables afterwards, a set of features for example, records
the `build_id` of the tables it read, and RISE UP refuses to use it once the tables have been
rebuilt, because a rebuild can change the values. And the dashboard shows the record under
*Preprocess*.

The fingerprint describes how the tables were made, not what they hold: it is computed from the
settings and the versions, not from the files, so it cannot show that a file was changed later. Nor
does it hold the `commit`, since a change to the documentation alone would then refuse a resume for
nothing. So if you run RISE UP from a copy of its repository and update that copy while a build is
interrupted, the resume goes on, and the command prints a warning naming the commit the build was
started with and the one resuming it: if the update changed how a table is computed, rebuild with
`--overwrite`. The record keeps every resume of the build's command under `resumed`, on the same
commit or another, so which code resumed the build can still be read once the warning is gone.
Like the commit, `resumed` is not part of the fingerprint and changes no identifier. A folder whose
tables you wrote yourself has no build record. Its build is then unknown, and nothing treats an
unknown build as out of date.

## The quality records

Some facts describe a whole recording and have no row to sit on: whether the accelerometer could
be calibrated (corrected for small errors in how its sensor reads gravity), what share of the
recording was worn, how many samples a plausibility check rejected. The commands for the
research-grade devices write them under `wearables/qc/` (`qc` for quality control), in a *quality
record* for each participant: a JSON file to read beside the tables. It is not a table: its
content differs from device to device, and nothing checks it.

```python
>>> sorted(path.name for path in Path("riseup-demo-sessions/wearables/qc").iterdir())
['e4_session_reconciliation.json', 'sub-demo-001_qc_summary.json', 'sub-demo-002_qc_summary.json', 'sub-demo-003_qc_summary.json', 'sub-demo-004_qc_summary.json']
```

There is **one quality record per participant**, `<participant_id>_qc_summary.json`. Every
research-grade device's record has the same fields at its top level, and a device may add its own:

| Field | Holds |
|---|---|
| `participant_id`, `subject_id`, `dataset` | who the record is about, and which device's command wrote it |
| `raw_signal_qc` | the checks on the raw signal and the limits they used, such as the range of temperatures `temp_avg` averaged (`temp_avg_range_c`), the share of samples out of range (for the temperature, outside 10–45 °C, a sign of a failing sensor), whether a calibration fit was applied (`calibrated`) or rejected (`calibration_rejected`), whether an applied fit met the calibration's target of an error below 0.01 *g* and lower than before (`calibration_target_met`: `false` for a last fit applied because it did not raise the error; for the participant, `true` only where every session's fit met it, and empty where a session had none applied), and the share of the recording worn. A temperature entry is empty (`null`) for a session without temperature; the participant's come from the sessions with one, beside their number without (`n_sessions_without_temperature`), and the sessions set aside, each with the reason (`sessions_set_aside`): under any wear method one too short to fill one epoch or shorter than the window non-wear is judged over (60 minutes under the default, 5 under `--wear-method detach`), and under `--wear-method detach` one without temperature |
| `time_axis`, `fs`, `resampling` | how the samples were placed in time: whether their times were recorded or rebuilt from the sampling rate, the rate of the regular clock when every session agrees on one, and what aligning them to that clock changed |
| `wear_method` | the method that judged wear |
| `timezone`, `single_timezone_assumed` | the time zone used to make the times local |
| `n_sessions`, `n_sessions_calibrated`, `n_sessions_calibrated_above_target`, `n_sessions_without_night` | the participant's sessions, how many were calibrated, how many of those by a last fit that did not meet the calibration's target, and how many gave no night |
| `sessions` | the same detail for each session, with the rate the device was set to (`device_fs`) beside the regular clock's (`fs`) |
| `sleep_nights` | the number of nights, how many failed a night check, the count of each code, and the bounds the checks used |
| `days` | the number of rows the participant has in `daily`, and how many are valid |

The E4's and the EmbracePlus's records add `modalities`, a summary for each of skin conductance
(`eda`) and the pulse (`bvp`) when the build processed them. Beside the sensor's own checks, it
says how many of the participant's sessions held no sample of the sensor (`n_sessions_skipped`),
names each of them with the reason (`sessions_skipped`: `no file` when the E4 session has no file
for it, `no samples` when the E4 file held no sample or no EmbracePlus block held one at a usable
rate, and `no block long enough` when its EmbracePlus blocks at a usable rate were all shorter
than `--min-block-s`), and whether that was every session (`every_session_skipped`). Each session's
entry under `sessions` says the same for that session alone (`skipped`).

```python
>>> qc = json.loads(Path("riseup-demo-sessions/wearables/qc/sub-demo-001_qc_summary.json").read_text())
>>> qc["days"]
{'n_days': 1, 'n_valid_days': 1}
>>> qc["sleep_nights"]["bounds"]
{'min_tso_duration_min': 180.0, 'max_tso_duration_min': 720.0, 'min_night_coverage_fraction': 0.75, 'sleep_efficiency_bounds': [0.0, 100.0], 'min_night_valid_hours': 16.0}
>>> qc["raw_signal_qc"]["calibrated"], round(qc["raw_signal_qc"]["wear_fraction"], 3)
(True, 0.951)
```

The other file in the folder is the device's **reconciliation**: the comparison, made before any
signal is read, between the recordings found on disk and the sessions the participants file lists,
with the recordings left out and why. The [E4 command](../../reference/commands/e4.md) writes
`e4_session_reconciliation.json` and the EmbracePlus command `eplus_deployment_reconciliation.json`;
the [E4](../devices/e4.md#which-recordings-are-processed) and
[EmbracePlus](../devices/eplus.md#which-recordings-are-processed) pages describe them. The dashboard
shows a participant's quality record in words, in *Explore*, under *Quality checks*.

The demo datasets that are made already processed, `episodic` and `longitudinal`, have no quality
records, and neither does a folder of tables you wrote yourself.

## Where to go next

For the method behind a column, go to its sensor page: the
[accelerometer](../sensors/accelerometer.md) for movement, wear and sleep,
[skin conductance](../sensors/skin-conductance.md), the [pulse](../sensors/pulse.md) and
[temperature](../sensors/temperature.md). For what one device fills, and what is worth knowing
about its data, go to its page: the [Axivity](../devices/axivity.md), the
[E4](../devices/e4.md), the [EmbracePlus](../devices/eplus.md),
[consumer devices](../devices/consumer.md) and [your own tables](../devices/own-tables.md). The
[page on the dataset folder](dataset-folder.md) describes the files around the tables. The tables
are the input to the features computed over windows of days. See [Features](../features.md).
