# Consumer devices

A consumer device is a wristband or watch that people buy for themselves and wear every day, such as
a Fitbit or an Apple Watch. It does not share its raw signal: what its manufacturer exports are
summaries that its own software has already computed, such as steps, heart rate and the night's
sleep. This page describes how those summaries reach the
[canonical tables](../tables/canonical-tables.md), the same few tables RISE UP makes for every
study: what an **adapter**, the piece of RISE UP that knows one device's format, does for a consumer
device, how wear is judged when there is no movement signal, how the manufacturer's sleep is kept,
and how each day's totals are built. This release ships no adapter for a consumer device yet, so the
page shows the route on the `longitudinal` demo dataset, months of hourly data from an invented
wristband.

## Why consumer devices take a route of their own

A research-grade device, such as the [Empatica E4](e4.md), gives the raw signal, and RISE UP works
everything out from it: the [accelerometer pipeline](../sensors/accelerometer.md) decides from the
movement how active the person was, whether the device was worn and when the person slept. A
consumer device has done its own working out, by its manufacturer's methods, and exports only the
results. There is no acceleration to detect wear from and none to score sleep from, so RISE UP's
sensor pipelines have nothing to process.

What RISE UP does instead is put the results where every later step expects to find them. The
adapter maps each summary onto the canonical column that means the same thing, and leaves every
other column empty:

```mermaid
flowchart LR
    X["Consumer device<br/>manufacturer's summaries"] --> A["Adapter<br/>maps the summaries"]
    A -->|"steps, heart rate"| W["Wear from coverage"]
    W --> E["epochs"]
    A -->|"the manufacturer's sleep"| I["intervals"]
    E --> D["daily"]
    E --> C["coverage"]
```

Three parts of this route need a rule of their own, and each has a section below. Whether the
device was worn is not in the export, so it is judged from how much data each hour holds. The
night's sleep is the manufacturer's, and is kept as it was exported. And each day's totals are
built from the hours, by the same function that builds them for a research-grade device. The
fourth table, `coverage`, lists the days that hold data; RISE UP derives it from `epochs` when the
tables are written, on this route as on every other.

## What a consumer device gives: the invented wristband

Consumer devices differ in what they export and how finely. The wristband of the `longitudinal`
demo is a simple one: it exports four summaries, three for each hour and one for each night, and
each has a canonical column waiting for it.

| The wristband exports | Unit | It goes to | In the table |
|---|---|---|---|
| the steps counted in each hour | steps | `steps` | `epochs` |
| the mean heart rate over each hour | beats per minute | `hr_avg` | `epochs` |
| how many minutes of the hour have a heart-rate reading | minutes, 0 to 60 | `n_valid_minutes` | `epochs` |
| each night's sleep: when it began and ended, the minutes asleep and the minutes awake | local times; minutes | `sleep_onset`, `wake_time`, `TST`, `WASO` | `intervals` |

Each hour becomes one row of `epochs`. An *epoch* is a fixed slice of time summarised by one row;
here it is an hour, so `epoch_length_s` is 3600 on every row. The `timestamp` is the start of the
hour, in local time, as in every canonical table. An hour in which the wristband recorded nothing
at all has no row. Every row also carries a `source`, here `demo_longitudinal_wristband`: the
study's acronym and the device, so that these values are never taken for another device's.

The columns the wristband has nothing for stay empty. It shares no acceleration, so the two
measures of movement, `enmo` and `mad`, are empty, and so are temperature, skin conductance and
pulse quality. Empty means "not measured", never zero.

To follow the examples, make the demo with four invented people, each wearing the wristband for
168 days:

```bash
python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4
```

It takes a couple of seconds on a recent laptop (an Apple M4 Pro), and under a quarter of a minute
for the default of 120 people. In the dashboard, **Make a demo dataset** on the Dataset tab makes
the same kind of dataset. The command ends by saying what it made:

```text
…
wrote        : riseup-demo-longitudinal
participants : 4 people, 24 sessions in the participants file; 8 files, 0.2 MiB
episodes     : 1 participant(s) have an episode during the recording
data problem : no hr sensor: demo-001, demo-004
data problem : low adherence: demo-003
data problem : lost device: nobody
data problem : early dropout: nobody
…
```

The demo plants the gaps that data from everyday wear have, so that you can see how the tables
record them. Everyone charges the band on some evenings, when it records nothing; takes it off for
a shower most mornings; and leaves it off for a whole night now and then. Two of these four
people, `demo-001` and `demo-004`, are given a wristband with no heart-rate sensor, and `demo-003`
often leaves the band off for a whole day. A larger demo also plants a lost device and a person
who drops out early. The 24 sessions of the summary are four-week blocks: the demo divides each
person's 24 weeks into six, each ending with a study visit. The
[getting started page](../../getting-started.md) describes the demo datasets, and the
[`python -m riseup.run.demo` page](../../reference/commands/demo.md) every option of the command.

The tables are read with
[`riseup.preprocessing.read_canonical_tables`](../../reference/api/read_canonical_tables.md):

```python
>>> from riseup.preprocessing import read_canonical_tables
>>> tables = read_canonical_tables("riseup-demo-longitudinal")
>>> {name: len(frame) for name, frame in tables.items()}
{'epochs': 16051, 'coverage': 672, 'intervals': 601, 'daily': 672}
>>> epochs = tables["epochs"]
>>> [column for column in epochs.columns if epochs[column].notna().any()]
['participant_id', 'session_id', 'timestamp', 'epoch_length_s', 'steps', 'hr_avg', 'n_valid_minutes', 'wear_flag', 'source']
```

Four people for 168 days of 24 hours would be 16,128 hours; the 77 that have no row are hours in
which a charging band recorded nothing. `daily` has one row per person and day (4 × 168 = 672).
`coverage` has one row per person, session and day with data, which here comes to the same 672,
because every day holds data and belongs to one session. `intervals` has one row for each of the
601 nights the wristband reported. The last line lists the columns of `epochs` that hold any
value: who and when (`participant_id`, `session_id`, `timestamp`), the epoch's length, the
`source`, and the four columns this page is about, `steps`, `hr_avg`, `n_valid_minutes` and
`wear_flag`.

## Wear, judged from coverage

Whether the device was worn matters here as much as on any route: an hour with no steps means one
thing if the band was on the wrist and another if it lay on a bedside table. A research-grade
device answers from movement, because a device lying still measures gravity and nothing else. A
consumer device's summaries hold no movement signal to judge it from.

What the summaries do show is how much of each epoch the device measured. The demo wristband
reads a heart rate only in the minutes it is on the wrist, so the number of minutes of an hour
that have a heart-rate reading says how much of that hour was measured. RISE UP calls this number
the epoch's *coverage*, and keeps it in the column `n_valid_minutes`. (This is coverage within one
epoch. The `coverage` table is something else: it lists the days that hold data.)

[`riseup.preprocessing.wear_from_coverage`](../../reference/api/wear_from_coverage.md) turns the
coverage into `wear_flag` by one rule: **an epoch counts as worn when its coverage reaches a
threshold.** The threshold is given in minutes (`min_valid_minutes`) or as a share of the epoch
(`min_valid_fraction`). When neither is given, it is a third of the epoch: 20 of the 60 minutes of
an hour, or 5 of a 15-minute epoch. The result has three states, not two:

| `wear_flag` | Read it as | When |
|---|---|---|
| `True` | worn: the device reported enough data | the coverage is at or above the threshold |
| `False` | not worn: the coverage was measured, and was too low | the coverage is below the threshold |
| `<NA>`, a missing value | unknown: there is no evidence either way | the coverage itself is missing |

```python
>>> import pandas as pd
>>> from riseup.preprocessing import wear_from_coverage
>>> minutes_with_heart_rate = pd.array([60, 20, 19, 0, None], dtype="Int64")
>>> wear_from_coverage(minutes_with_heart_rate, epoch_length_s=3600)
<BooleanArray>
[True, True, False, False, <NA>]
Length: 5, dtype: boolean
```

Twenty minutes are enough and nineteen are not. The hour whose count is missing is neither worn
nor not worn. A count that cannot be, such as 61 minutes in an hour, is refused with an error
rather than corrected.

That third state is there for a reason. Some trackers have no heart-rate sensor at all. Their
coverage is missing in every hour, and calling those hours "not worn" would record a fact about
the hardware as a fact about the person: someone who wore a simple step counter every day would
look like someone who never put the device on. So a missing coverage gives **unknown**, and the
tables keep the two cases apart.

The rule is RISE UP's own, and deliberately plain. It is a threshold on how much data an epoch
holds, not a published method for detecting non-wear, and RISE UP makes no claim that it has been
validated. The default of a third is RISE UP's own choice as well and has no published basis,
which is why it is a setting. Steps play no part in the rule, on purpose: a sleeping person takes
no steps for hours while their heart rate is measured perfectly well, so a rule that read "no
steps" as "not worn" would discard every night.

### What it looks like in the demo

Here are an evening and a night of `demo-003`, the person who often leaves the band off:

```python
>>> one = epochs[epochs["participant_id"] == "demo-003"]
>>> hours = one[one["timestamp"].between("2025-01-19 20:00", "2025-01-20 08:00")]
>>> print(hours[["timestamp", "steps", "hr_avg", "n_valid_minutes", "wear_flag"]].to_string(index=False))
          timestamp  steps  hr_avg  n_valid_minutes  wear_flag
2025-01-19 20:00:00    0.0   72.52               29       True
2025-01-19 21:00:00  540.0   85.98               13      False
2025-01-19 22:00:00 1850.0   86.03               53       True
2025-01-19 23:00:00    0.0     NaN                0      False
2025-01-20 00:00:00    0.0     NaN                0      False
…
2025-01-20 06:00:00    0.0     NaN                0      False
2025-01-20 07:00:00    0.0   69.97                2      False
2025-01-20 08:00:00  103.0   71.67               42       True
```

That evening the band was on its charger for over an hour and recorded nothing. The hour from
20:00 keeps 29 minutes of heart rate and counts as worn. The hour from 21:00 keeps 13 and does
not, although the person walked 540 steps in them: `wear_flag` says whether the hour's coverage
reaches the threshold, not whether the band touched the wrist at some moment in it, and the steps
are kept whatever the flag says. From 23:00 the band was off the wrist for the night. It went on
recording, so those hours have rows, with no steps, no heart rate, a coverage of 0 and
`wear_flag` `False`. The next morning the band was back on the wrist for 2 minutes of the hour
from 07:00, too few to count; the hour from 08:00, with 42, is the first worn one.

The figure shows those hours within three days, and the same three days of `demo-001`, whose
wristband has no heart-rate sensor:

<figure markdown="span">
  ![Three days of two invented people, one row per hour. For the first, the minutes with a heart-rate reading in each hour against the threshold of 20 minutes, and the steps, with the hours counted as not worn shaded; for the second, whose wristband has no heart-rate sensor, the steps alone, with wear unknown throughout.](../img/wear-from-coverage.svg)
  <figcaption>Three days, 19 to 21 January 2025, of two invented people from the
  <code>longitudinal</code> demo, one row per hour. Above, a person whose wristband reports heart
  rate: each hour's coverage, with the threshold of 20 minutes as a dashed line, and the steps;
  grey marks the hours counted as not worn. Below, a person whose wristband has no heart-rate
  sensor: the steps are there, and wear is unknown in every hour.</figcaption>
</figure>

In the top panel each bar is an hour's coverage. The hours whose bar stays below the dashed line
are shaded grey: one on the Sunday evening, while the band was charging, and the night that
follows. The next night, when the band stayed on, is as fully covered as the days. In the bottom
panel there is no coverage to draw, so no hour can be called worn or not worn, and yet the steps
are all there.

Over the whole demo, the three states divide like this, in hours:

```python
>>> flag = epochs["wear_flag"]
>>> states = pd.DataFrame({
...     "participant_id": epochs["participant_id"],
...     "worn": flag.fillna(False),
...     "not worn": (~flag).fillna(False),
...     "unknown": flag.isna(),
... })
>>> print(states.groupby("participant_id", as_index=False).sum().to_string(index=False))
participant_id  worn  not worn  unknown
      demo-001     0         0     4015
      demo-002  3950        61        0
      demo-003  2846      1168        0
      demo-004     0         0     4011
```

When you use `wear_flag` to choose hours, say what unknown should count as.
`epochs["wear_flag"].fillna(False)`, as in the first column above, keeps only the hours known to
be worn; it is the cautious reading, and the one RISE UP's own summaries use. Reading unknown as
worn is almost never right.

The coverage stays on every row, so a different threshold needs no new tables: apply the function
again. Asking for 45 minutes instead of 20 takes 268 hours out of the 6,796 worn ones:

```python
>>> stricter = wear_from_coverage(epochs["n_valid_minutes"], epoch_length_s=3600, min_valid_minutes=45)
>>> int(epochs["wear_flag"].sum()), int(stricter.sum())
(6796, 6528)
```

One column therefore carries two kinds of evidence. On a research-grade device, the `wear_flag`
of the table made from the raw signal (the minute table, by default) is a physical statement, read
from movement, and it is never unknown. On a consumer device it is a statement about the data. The
`source` on the same row says which device a row came from, and so which of the two it is. The
hourly tables of a research-grade device sit in between: they use the same function, on the number
of worn minutes in each hour, with half the hour as the threshold by default.

## The manufacturer's sleep, as exported

On a research-grade device, RISE UP scores sleep itself, minute by minute, from movement. A
consumer device's summaries have no movement to score. Its manufacturer has already decided when
the person slept, by its own method, and reports each night. RISE UP takes what is reported as it
was exported and does not score the night again, because there is nothing to score it from.

Each night the wristband reports becomes one row of `intervals`. Four of its values are the
wristband's own: when the sleep began (`sleep_onset`) and ended (`wake_time`), the minutes asleep
(`TST`, total sleep time) and the minutes awake in between (`WASO`, wake after sleep onset). Two
more are worked out from them when the demo's tables are made: `sleep_efficiency`, the
minutes asleep as a percentage of the time from `sleep_onset` to `wake_time`, and `midpoint`, the
time halfway between the two. RISE UP then runs on each night the plausibility checks it runs on
a research-grade device's nights, and writes what they find in `night_qc_pass` and
`night_qc_flags`. The checks flag a night; they change no value and drop no row. In the demo
every night passes.

A night is dated by the evening it begins, so a sleep that starts just after midnight on the 17th
belongs to the night of the 16th:

```python
>>> nights = tables["intervals"]
>>> mine = nights[(nights["participant_id"] == "demo-003") & nights["night_date"].between("2025-01-16", "2025-01-20")]
>>> print(mine[["night_date", "sleep_onset", "wake_time", "TST", "WASO", "sleep_efficiency"]].to_string(index=False))
night_date         sleep_onset           wake_time   TST  WASO  sleep_efficiency
2025-01-16 2025-01-17 00:09:00 2025-01-17 07:12:00 408.0  15.0             96.45
2025-01-18 2025-01-18 23:56:00 2025-01-19 08:18:00 485.0  13.0             96.61
2025-01-20 2025-01-21 00:56:00 2025-01-21 08:01:00 395.0  30.0             92.94
```

The nights of the 17th and the 19th have no row. The band was off the wrist on both (the second is
the grey night of the figure), and the demo wristband reports a night only when it was worn for at
least half of it. A night without a row is a night that was not measured, not a night without
sleep.

Two things stay empty on this route, both on purpose. In `epochs`, the column `sleep_stage`, which
says for each epoch whether the person was asleep, is empty: the wristband gives each night's
totals, not a record of every minute. And in `intervals`, a column stays empty when the manufacturer
has no value that means what the column means. The demo wristband reports no sleep latency, the time
taken to fall asleep, so `sleep_latency` is empty on every night. The demo says so in its
`dataset_description.json`, under `UnusableColumns`, with the reason, and an experiment that asks
for that column is refused with that reason rather than run on nothing (the
[dataset folder page](../tables/dataset-folder.md#the-studys-description-dataset_descriptionjson)
describes the file). The same holds when a manufacturer reports a different quantity under a similar
name. A sleep "score", for instance, is not `sleep_efficiency`, a percentage of the sleep period,
and does not belong in that column.

## Days: how the `daily` table is built

Months of everyday wear are usually analysed by the day: how many steps, and was the device worn
enough for the day to count? The demo's `daily` table is built from its `epochs` by
[`riseup.preprocessing.build_daily_table`](../../reference/api/build_daily_table.md), the same
function that builds `daily` for a research-grade device, so that "a valid day" is decided in one
way whatever the device.

The function takes one person's epochs and gives one row for each calendar day from the first
complete day to the last. A day between them on which the device recorded nothing still has a row,
with no wear and an empty `steps_total`, so that a gap is counted as days that are not valid and is
never skipped silently. A part-recorded day at the start or the end of a recording has no row,
because half a day's steps would read as a quiet day. For each day:

| Column | How it is computed |
|---|---|
| `steps_total` | the sum of the day's `steps` over every epoch, worn or not; empty when no epoch of the day reported steps |
| `wear_minutes` | the number of the day's epochs with `wear_flag` `True`, times the epoch's length in minutes |
| `n_valid_hours` | the number of the day's hours in which at least half of the epochs whose wear is known were worn |
| `is_valid_day` | whether the wear time reaches 16 hours: the default of the R package GGIR (Migueles et al. 2019) for accelerometer recordings, which its documentation gives as the default of its `includedaycrit` argument (GGIR configuration parameters, version 3.4-0); applying it to a consumer device is RISE UP's own choice |

Both thresholds can be changed (`min_wear_fraction_per_hour`, 0.5 by default, and
`min_valid_hours_per_day`, 16 by default), and both are written on every row, so a table always
says which rule made it. With hourly epochs, as here, an hour is one epoch, so `n_valid_hours` is
simply the number of worn hours, and each worn hour counts as a whole hour of wear. The demo
wristband's hours count as worn from 20 minutes of heart rate, so a valid day can hold as little
as 16 × 20 = 320 measured minutes.

The function reads wear from `wear_flag` alone, so it needs no other column named. Its parameter
`signal_column` is deprecated: no column of `daily` depends on it, and naming one gives a
`FutureWarning` and the same table.

```python
>>> from riseup.preprocessing import build_daily_table
>>> daily = build_daily_table(one)
>>> days = daily[daily["date"].between("2025-01-18", "2025-01-21")]
>>> print(days[["date", "steps_total", "wear_minutes", "n_valid_hours", "is_valid_day"]].to_string(index=False))
      date  steps_total  wear_minutes  n_valid_hours  is_valid_day
2025-01-18          0.0           0.0              0         False
2025-01-19       3654.0        1320.0             22          True
2025-01-20       4432.0         960.0             16          True
2025-01-21       6218.0        1440.0             24          True
>>> stored = tables["daily"]
>>> daily.equals(stored[stored["participant_id"] == "demo-003"].reset_index(drop=True))
True
```

These are the days of the figure, and the day before. On the 18th the band recorded all day and
was never worn: the total of 0 steps is a measured zero, and it is `is_valid_day` that says the
day should not be read as a day without walking. The 19th loses two hours, the charging hour and
the last hour before midnight. On the 20th the first worn hour is the one from 08:00, and the day
reaches exactly 16 worn hours, which is enough: a day at the threshold is valid. The last line
shows that the table the demo stored for this person is exactly what the function returns.

**Unknown wear is never counted as worn.** For the two people whose wristband has no heart-rate
sensor, every day has zero wear minutes and none is valid, although their steps are all there:

```python
>>> no_sensor = stored[stored["participant_id"] == "demo-001"]
>>> print(no_sensor[["date", "steps_total", "wear_minutes", "is_valid_day"]].head(3).to_string(index=False))
      date  steps_total  wear_minutes  is_valid_day
2025-01-13      11360.0           0.0         False
2025-01-14       8903.0           0.0         False
2025-01-15       8852.0           0.0         False
>>> stored.groupby("participant_id")["is_valid_day"].sum().to_dict()
{'demo-001': 0, 'demo-002': 165, 'demo-003': 119, 'demo-004': 0}
```

For them, read `is_valid_day` `False` as "not shown to be valid", never as "shown to be invalid".
Whether such people are kept, on a rule about their steps for example, is a choice for the
analysis; `daily` gives the steps and the wear to make it with, and does not make it.

## What you get, and what is worth knowing

The four canonical tables, as every route gives them, with the columns a consumer device can fill.
For the demo wristband:

| Table | Filled | Empty |
|---|---|---|
| `epochs`, one row per hour | `steps`, `hr_avg`, `n_valid_minutes`, `wear_flag` | movement (`enmo`, `mad`), `temp_avg`, skin conductance (`eda_*`), `bvp_quality_mean`, `sleep_stage` |
| `intervals`, one row per night | `night_date`, `sleep_onset`, `wake_time`, `TST`, `WASO`, `sleep_efficiency`, `midpoint`, and the night's plausibility checks (`night_qc_pass`, `night_qc_flags`) | `sleep_latency`, `coverage_fraction`, the epoch-based counterparts (`TST_epoch` and the like), night-time pulse variability (`prv_*`) |
| `daily`, one row per day | `steps_total`, `wear_minutes`, `n_valid_hours`, `is_valid_day`, and the two thresholds | `resting_hr`, which `build_daily_table` leaves empty |
| `coverage`, one row per person, session and day with data | every column | |

A real consumer device fills what its manufacturer exports, which may be more or less than this.
The [canonical tables page](../tables/canonical-tables.md) describes every column.

Five things are worth knowing when you analyse data of this kind:

- **Wear is a statement about the data.** `wear_flag` says that an hour held enough heart-rate
  readings, not that movement showed the band on a wrist. An hour can hold steps and count as not
  worn, as the hour with 540 steps above does.
- **Unknown wear is not non-wear.** A person whose tracker has no heart-rate sensor has unknown
  wear throughout, no valid day, and all their steps. Decide what unknown counts as before you
  filter on `wear_flag` or on `is_valid_day`.
- **A worn hour counts whole.** In `daily`, with hourly epochs, each worn hour adds 60 minutes of
  wear time however much of it was measured. On 20 January above, the hour from 08:00 has 42
  minutes of heart rate, counts as worn, and takes the day to exactly 16 hours. The minutes
  measured are in `n_valid_minutes`.
- **The values are the manufacturer's, and nothing is cleaned.** RISE UP does not derive a
  consumer device's steps, heart rate or sleep again, and makes no claim about their validity:
  what they were validated against is a question for the manufacturer and for the studies of that
  device. The tables keep what was exported, an implausible value included, and `steps_total` sums
  every hour of the day. A ceiling on implausible values is set later, when features are computed.
  See [Features](../features.md).
- **The same columns, not the same scale.** The canonical tables give every study one format;
  they do not harmonise values across devices. A consumer device's heart rate and a pulse rate
  RISE UP computed from a research-grade device's sensor share the column `hr_avg` and are not the
  same measurement, and a consumer study has `steps` where a research-grade one has `enmo`. The
  `source` column is how values from different devices are kept apart.

## What this release ships

This release ships no adapter for a consumer device.
An adapter for the consumer data of the All of Us Research Program (Fitbit) is built and will be released later.

What it does ship is everything the route shares: `wear_from_coverage` and `build_daily_table`,
the checks that every table passes before it is used, and the `longitudinal` demo, whose tables
were made with those two functions. So if your study has a consumer device's export today, you can
map it onto the canonical tables yourself. Put each summary in the column that means the same
thing, leave the rest empty, judge wear from the coverage your export has, build `daily` from your
`epochs`, and have RISE UP check the result. The [Your own tables](own-tables.md) page shows how
to write the tables and how to check them.

**For the coverage, count what your export lets you count.** If it gives heart rate minute by
minute, an epoch's coverage is the number of its minutes that have a reading. If it gives nothing
to count, leave `n_valid_minutes` missing on those rows: wear is then unknown, as it is for the
demo's two people without a heart-rate sensor. Do not write zeros: a coverage of 0 is a measured
one, and counts as not worn. `wear_from_coverage` takes the column with its missing values;
called with no coverage at all, it stops with an error, because it does not invent wear.

**What you supply** is therefore the tables themselves, in a dataset folder with the two files
every dataset folder has. In `dataset_description.json`, the `Acronym` is the study's short name,
the first part of the `source` on every row (`demo_longitudinal` in the demo), and the
`TabularFileFormat` is the format the tables are stored in. The participants file must have a
`participant_id` column, and this route asks for no other: neither function on this page reads
the file. The [dataset folder page](../tables/dataset-folder.md) describes both files.

**No recording is refused on this route**, because with no adapter RISE UP reads no file of the
device. What the two functions refuse is a value that cannot be, and they name it and correct
nothing: `wear_from_coverage` stops on a coverage below zero or longer than its epoch, or on a
threshold outside the epoch; `build_daily_table` stops on epochs that hold more than one person,
epoch length or `source`, because it builds one person's days at a time, and on a `timestamp`
given twice or carrying a time zone, because either would move a day's count. A recording with no
complete calendar day gives an empty `daily`.

## Where to go next

[Your own tables](own-tables.md) is the next step if you have a consumer device's export to bring.
The [canonical tables page](../tables/canonical-tables.md) describes every column, and the
reference pages of [`wear_from_coverage`](../../reference/api/wear_from_coverage.md) and
[`build_daily_table`](../../reference/api/build_daily_table.md) every parameter of the two
functions. For how the same questions are answered from a raw signal, read the
[accelerometer page](../sensors/accelerometer.md).

## References

- GGIR configuration parameters, version 3.4-0: the documentation of each argument of the R
  package GGIR and its default.
  [wadpac.github.io/GGIR/articles/GGIRParameters.html](https://wadpac.github.io/GGIR/articles/GGIRParameters.html)
- Migueles JH, Rowlands AV, Huber F, Sabia S, van Hees VT (2019) GGIR: a research
  community–driven open source R package for generating physical activity and sleep outcomes
  from multi-day raw accelerometer data. *J Meas Phys Behav* 2:188–196.
  [doi:10.1123/jmpb.2018-0063](https://doi.org/10.1123/jmpb.2018-0063)
