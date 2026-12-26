# Features

A *feature*, in RISE UP, is one number that summarises one signal over one window of whole days,
for one person: the mean of a week of hourly step counts, say, or how closely that week's days
followed the same daily rhythm. Computing features is the step of a study that follows
[preprocessing](preprocessing.md): it reads the [canonical tables](tables/canonical-tables.md) and
writes two tables of its own, with one row per window, which the models of a study can read. This
page explains why RISE UP summarises a recording over windows of days, how the windows are cut,
what is computed in each, how each window's quality is judged, and the six settings you choose. It
ends with an example you can run.

## Why summarise over windows of days

The canonical tables hold one row per *epoch*, a fixed slice of time such as an hour, so a week of
hourly steps is 168 numbers for each person. The questions a study asks are rarely about one of
them. Does this person's day follow a regular rhythm? How active are they on a typical day, and how
much does that vary? Does the rhythm weaken during an illness? Each is a question about a pattern,
and a pattern takes several days to show.

The study demo, which the example at the end of this page makes, shows why. It holds 20 invented
people who wear a wristband for up to 24 weeks, with their steps and pulse rate in hourly rows. The
demo's cases were made to walk less than its controls, and during an invented episode, which half
of the cases go through, a case's day flattens: the busiest and the quietest hours draw closer
together. No single hour shows that. A week of hours does, once it is summarised as how strongly
the steps rise and fall over the average day.

Windows of days are the unit for three reasons. A daily rhythm is a pattern that repeats from one
day to the next, so judging how regular it is means comparing the same hours across days: 3 pm on
Monday with 3 pm on Tuesday, and so on through the week. A summary over a fixed number of days is
comparable between people, however long each person's recording is. And a model compares people on
the same summaries: every window becomes one row with the same columns, cut by the same rules, so
that differences between people come from their recordings and not from how the recordings were
cut. With a new window started every day, a long recording also becomes a series of overlapping
weeks, which can follow a rhythm as it weakens and recovers.

## The big picture

The step reads one signal from the `epochs` table and works through it one person at a time:

```mermaid
flowchart LR
    E["epochs<br/>one signal"] --> S["Stretches of recording<br/>broken at long gaps<br/>and between sessions"]
    S --> W["Windows<br/>of whole days"]
    W --> H["An hourly matrix<br/>per window"]
    H --> C["Circadian features"]
    W --> D["Descriptive features"]
    C --> F["A feature set:<br/>feature table and<br/>window quality table"]
    D --> F
```

Each person's recording is first split into stretches, broken wherever the device recorded nothing
for longer than you allow and wherever one recording session ends and the next begins. Windows of
whole days are cut from each stretch. For each window, RISE UP arranges the signal into an hourly
matrix, one row per day and one column per hour of the day, and computes the circadian features
from it; the descriptive features are computed from the window's epochs directly. Each window then
gives one row in each of two tables, the *feature table* and the *window quality table*, saved
together under `features/` as a *feature set*. The sections below take these steps in turn.

## Windows

A window is a run of whole calendar days, midnight to midnight, in one person's recording. By
default it is 7 days long and a new one starts every day, so consecutive windows share six of their
days. Such windows are not independent observations: each person gives many overlapping rows, so a
statistical test that counts the rows as separate observations overstates how much evidence there
is. The length can be from 1 to 28 days, and the step from 1 day to the window's length:
back-to-back weeks are 7-day windows stepped by 7 days. Three rules decide where windows may lie.

**Windows hold whole days only.** A recording rarely starts at midnight: a device put on at 8 pm
records only the evening of its first day. An average over that day would be biased by the hours
it happens to cover, so RISE UP leaves the partial days at either end of each stretch out of every
window. A recording with fewer complete days than the window's length gives no window at all. Each
recording of the [`sessions` demo](../reference/commands/demo.md) runs for 41 hours, from 8 pm to
1 pm two days later, so it holds one complete day: 7-day windows give it none, and 1-day windows
give it one.

**Windows never bridge a gap longer than you allow.** Devices go silent: a flat battery, a band
left on its charger, a device lost for weeks. A gap, here, is a run of days on which the device
recorded nothing at all. A day it recorded while lying on a table is not a gap: it holds epochs,
marked not worn, and counts against the window's quality instead (below). You set the longest gap a
window may bridge, and a window that would span a longer one is not made at all, rather than made
and flagged. A feature is one number: a mean over a week of which three days are missing looks
exactly like a mean over a whole week, and has no room to say that three of its days did not
exist. In the study demo two people lose their band for 21 days, and with a gap of 1 day allowed,
no window spans their loss. A missing day that a window does bridge has no valid hours, so it
counts against the window's valid days.

**Windows stay inside one session.** A *session* is one deployment of a device on a participant. By
default a window never runs from one session into the next, even when the two abut with no gap
between them, because two deployments are two separate observations. In the study demo the 24
weeks are six sessions of four weeks, each ending at a study visit, which is a row of
the participants file with that day's symptom score, so 7-day windows started every day give 22
windows in each session: 132 for each person recorded for the whole 24 weeks with no long gap,
where windows allowed to cross sessions would give 162. The option `--no-respect-sessions` lets
windows cross, except in a study whose `dataset_description.json` declares its `DeploymentRegime`
as `"episodic"`: a device issued for a set wear period and then returned, such as an E4 worn for
two days. Between two of its sessions the device is at the study centre, not on the participant, so
a window joining them would invent the days between, and RISE UP refuses the option. A study
declared `"continuous"`, where each person keeps the device throughout, as in the study demo with
its six sessions per person, or declaring nothing, may use it. The [dataset
folder](tables/dataset-folder.md#the-studys-description-dataset_descriptionjson) page describes the
field.

## What each window holds

Each window's row holds two families of features. They answer different questions, and they use
the recording differently.

**The circadian features** describe the signal's 24-hour pattern. They are computed from the
window's hourly matrix: one row per day, one value per hour of the day, each value the signal's
mean over the hour's worn epochs. An hour holds a value only when at least half of its epochs
whose wear is known are worn (RISE UP's own setting, not a published standard), and only on a
valid day; every other hour is left missing rather than filled in. Several measures also read the
window's *average day*: for each clock hour, the mean of that hour over the window's valid days on
which it holds a value. The measures are the established ones for rest-activity rhythms:

- the *cosinor*, a cosine curve with a 24-hour period fitted to the values by least squares (the
  method is reviewed by Cornelissen 2014), reported as its mean level (the MESOR), its amplitude,
  the clock hour of its peak (the acrophase) and the share of the variance it accounts for. RISE UP
  fits it twice, to the window's average day and to the whole series of its hours;
- *interdaily stability* (IS), how closely the days follow the same 24-hour pattern, and
  *intradaily variability* (IV), how much the signal jumps from one hour to the next, both with
  the formulas of Witting et al. (1990);
- *L5* and *M10*, the mean of the 5 least active and of the 10 most active consecutive hours of
  the window's average day (van Someren et al. 1996), each with the hour its run starts;
- the *relative amplitude* (RA), the difference between M10 and L5 divided by their sum (van
  Someren et al. 1999).

RISE UP computes these in its own code, and each is a function you can call on an hourly array of
your own: [`riseup.preprocessing.fit_cosinor_profile`](../reference/api/fit_cosinor_profile.md),
[`fit_cosinor_series`](../reference/api/fit_cosinor_series.md),
[`compute_is`](../reference/api/compute_is.md), [`compute_iv`](../reference/api/compute_iv.md),
[`compute_l5_m10`](../reference/api/compute_l5_m10.md) and
[`compute_ra`](../reference/api/compute_ra.md). The cosinor is fitted to the values after a
transform you choose (below); the other measures use the values as they are.

A window gets circadian features only when at least 7 of its days are valid: RISE UP's own
setting, which can be lowered to 5, and a lower value is refused. A daily rhythm is judged by
comparing days, and the measures need enough of them to compare. A day is valid when it holds at
least 16 hours of wear, its worn epochs added up: the default of `includedaycrit` in GGIR, an
open-source R package for accelerometer data, as its documentation (version 3.4-0) gives it. That
documentation does not say what data the 16 hours were chosen on, and RISE UP applies them
unchanged on every device and signal.

**The descriptive features** are the window's mean, its standard deviation and its coefficient of
variation (the standard deviation divided by the mean). They are computed from the window's epochs
themselves, not from the hourly matrix, and are computed for every window, whether or not it passes
the quality checks, because a mean needs no minimum number of days. Which epochs enter them is one
of the six settings.

The signal is one column of `epochs`, such as `enmo`, the movement, on the tables of a
research-grade device, or `steps` and `hr_avg`, the pulse rate, on those of a consumer device.
`mad` is refused, because it measures how much each epoch's movement varies about its own mean, and
a window's mean of it would be a different quantity under the same name. [Circadian and
descriptive features](features/circadian-and-descriptive.md) gives each measure's method, its
publication, its formula as RISE UP computes it, and every column of the two tables.

## How each window's quality is judged

Every window has a row in the window quality table, which records what was measured in it: how
many of its days are valid, how many of its hours, how many hours of its average day hold a value,
how many values were set aside as implausible, and whether the window holds a change of the clocks
to or from daylight saving time. Its column `qc_pass` says whether the window's circadian columns
can be used. It is true when the window has at least 7 valid days and its average day holds a value
in at least 16 of its 24 hours, both RISE UP's own settings: the second catches an hour missing on
every day of the window, such as a band always charged at the same time of the evening, which would
leave a hole in the average day. A window that fails keeps its row in both tables. Its circadian
columns are empty, its descriptive ones are computed as usual, and `qc_fail_reasons` names each
check it failed (`INSUFFICIENT_VALID_DAYS`, `INSUFFICIENT_PROFILE_BINS`). When you give the
recordings' time zone (`--timezone`), a window holding a change of the clocks fails too
(`DST_TRANSITION`), but keeps its circadian values: they can be computed, but one of its days is
not 24 hours long.

A window shorter than the minimum number of valid days can never meet it: a 3-day window cannot
hold 7 valid days. Every such window reports `CIRCADIAN_NOT_APPLICABLE` in place of the two
reasons above, because the circadian question was not asked of it, rather than asked and failed.
Its circadian columns are empty and its descriptive features are computed as usual, so short
windows still serve, for a series of daily means for example. On the study demo, 3-day windows of
steps give 2,868 windows, every one of them `CIRCADIAN_NOT_APPLICABLE`.

In the example below, 1,749 of the study demo's 2,420 weekly windows of steps pass. Of those that
fail, 264 are the windows of the two people whose band has no pulse sensor, so that whether it was
worn is never known: no hour of theirs counts as worn, so their windows have neither a valid day
nor a populated hour. Most of the rest belong to the two people who were made to leave the band off
for whole days at a time, about three days in ten.

## The six settings with no default

Six settings change what a feature means, and the right value depends on the study, so RISE UP has
no default for them and asks you instead: the command refuses to start without them, and in the
dashboard the Compute features button stays disabled until each is chosen. Three of them depend on
the signal (`--hourly-wear-rule`, `--max-signal-value` and `--cosinor-transform`), and take one
value for every signal or one for each, as in `steps=log1p,hr_avg=raw`. [`python -m
riseup.run.windowing`](../reference/commands/windowing.md) lists every other option, each with its
default.

`--signal-column` chooses which epoch column is summarised (`steps`, `hr_avg`, `enmo`, …). It
names the feature set and has no default, because a guessed column could summarise a different
measurement altogether.

`--max-gap-days` is the longest run of missing days a window may bridge; a window that would span
a wider gap is not made at all. Choose it from the gaps between the study's recorded days: 1 for a
wristband worn continuously that misses a charging day, 0 for a study whose sessions are months
apart. The dashboard can count, on a sample of participants, how many windows each gap would give.

`--descriptive-gate` decides which epochs enter the mean, the standard deviation and the
coefficient of variation. `worn` takes only epochs known to be worn; `observed` takes every epoch
holding a value that is not known to be non-wear, so a device that cannot tell wear still gives a
24-hour mean. On a count such as steps, that mean also takes the hours the device recorded while
off the wrist, as zero steps, unless something marks them as not worn: it is a mean over the
recorded day, not over the worn day. The circadian features are not affected. The two people of the
study demo whose band has no pulse sensor have no epoch known to be worn (see [the three states of
`wear_flag`](tables/canonical-tables.md#the-three-states-of-wear_flag)): under `worn` their windows
would have no mean at all.

`--hourly-wear-rule` decides how an hour's wear is judged for the circadian features. `flag` uses
the wear flag as given; `flag_or_signal` also counts an epoch with a positive reading as worn, even
one the wear flag calls not worn. That is true of a step count (a step means the wrist moved) and
not of acceleration, so `flag_or_signal` is refused on any column but `steps`. A person whose
device never says whether it was worn, such as the two people of the study demo whose band has no
pulse sensor, keeps `flag`: steps alone would count only their waking hours as worn, and leave
their nights out.

`--max-signal-value` is a ceiling above which a value is taken as a failed measurement and set to
missing, or `none`. The epoch and its hour stay, and the quality table counts the values set
aside (`n_epochs_implausible`). For hourly steps, choose a ceiling above what anyone can walk in an
hour: one impossible hour can move a week's mean many-fold, and the quality checks, which measure
coverage, cannot see it.

`--cosinor-transform` is the transform applied to the values before the cosinor fit, and only
there: `log1p`, the logarithm of the value plus one, for step counts; `log_mg_plus_1`, the
logarithm of the movement in milli-*g* plus one, for `enmo`; `raw` for none. `log1p` is allowed
only on `steps` and `log_mg_plus_1` only on `enmo`; `raw` is allowed on any column. The MESOR and
the amplitude are then in the transformed units.

The study demo's command chooses `steps` and `hr_avg`; a gap of 1 day, for a wristband worn day
and night; the `observed` gate, so that the two people whose band cannot tell wear keep their
means; `flag_or_signal` for steps and `flag` for pulse rate; no ceiling, because the invented steps
hold no failed measurement, where real step counts would take one; and `log1p` for steps and `raw`
for pulse rate.

The quality thresholds, such as the 7 valid days, have defaults, and each window's row in the
quality table records the values it was judged by.

## Feature sets

A run writes one *feature set* for each signal and window it is given: a folder under `features/`
named after what it holds. `E3600_L7_S1_steps` holds the features of `steps`, from epochs of 3,600
seconds (an hour), in 7-day windows stepped by 1 day. The folder holds the two tables, saved in
parts, one for each batch of participants, beside `config.json`, the record of the settings the
set was computed with and of the version of RISE UP that computed it, and a marker, `_COMPLETE`, which is written once every batch has its part
saved. A set read in Python before that comes with a warning, since participants may be missing from
it. A stopped run is resumed by the same command. With another batch size or other participants
the resume is refused: the
[command card](../reference/commands/windowing.md#when-it-stops-or-refuses) explains why.

What is not in the name (the gap, the gate, the wear rule, the ceiling, the transform, the quality
thresholds, the time zone, whether windows stay inside sessions) is in `config.json`. A command that
names an existing set with a different value of any of these is refused before it computes anything,
with a line for each one that differs, and `--overwrite` computes the whole set again under the new
settings. So the windows of one feature set share these settings. Their values compare only between windows of one `source`, the study and device a row
came from: the canonical tables give every study a common format, not harmonised values, so a mean
of steps from one device is not a mean of steps from another.

One command can write several feature sets: `--signal-column steps,hr_avg` writes one for each
signal, and `--window-length 7,28` one for each length, every signal at every length, reading the
`epochs` table once for all of them. To see which feature sets a folder holds, list its folder
`features/`, as the example does.

## In the dashboard

Features is the second part of the **Preprocess** tab, beside Canonical tables. It lists the
feature sets the dataset holds, each marked complete or unfinished, with every setting of each
under Settings of each feature set, where the button Use these settings fills the form with an
existing set's settings. Below, the form follows the command in six numbered parts: ① What to
compute, the resolution, the signal and the windows; ② Decisions with no default, the five
settings besides the signal, offering only the choices the signal allows; ③ Quality thresholds,
with an Advanced part for sessions, a split and the batch size; ④ Command, the command it will
run; ⑤ Cost, how much of the tables it will read; and ⑥ Run, with the Compute features button.
Under the gap, What does this choice do to my data? measures how many windows each gap would give.
The dashboard computes one signal at a time: to add another with the same windows, choose it
under ① once the run has finished.

The windows a study's models read are chosen on the Study design tab, at its third step, Windows:
a feature set's windows, or windows set by hand. A model that reads features can use only a
complete feature set whose windows are the study's, with the same resolution, length, step and
gap, and with windows kept inside sessions. So compute one feature set for each signal you want
to model, with the same window choices each time. [Study design](study-design.md) explains that
step.

## An example

This example makes the study demo and computes its features, for steps and pulse rate in one run:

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

The plan's `batches` line means one batch of up to 25 people, still to compute. The run takes
about five seconds on an Apple M4 Pro, for 20 people recorded for up to 24 weeks each.
The two `configuration` lines name the two feature sets, which sit side by side in the folder.
In Python, [`riseup.preprocessing.list_feature_sets`](../reference/api/list_feature_sets.md) lists
them and [`riseup.preprocessing.read_feature_tables`](../reference/api/read_feature_tables.md)
reads one:

```python
>>> from riseup.preprocessing import list_feature_sets, read_feature_tables
>>> list_feature_sets("riseup-demo-study")
['E3600_L7_S1_hr_avg', 'E3600_L7_S1_steps']
>>> tables = read_feature_tables("riseup-demo-study", "E3600_L7_S1_steps")
>>> features, quality = tables["windowed_features"], tables["window_qc"]
>>> len(features), len(quality), int(quality["qc_pass"].sum())
(2420, 2420, 1749)
```

Each table has a row for every window, and both name it by the same four columns:
`participant_id`, `session_id`, `window_start` and `window_end`. Here are the first three
windows of one person, `demo-005`: the mean steps per hour over each week, their standard
deviation, the clock hour at which the fitted cosinor peaks, and the window's quality.

```python
>>> person = features["participant_id"] == "demo-005"
>>> columns = ["window_start", "window_end", "mean", "sd", "cosinor_series_acrophase_h"]
>>> print(features.loc[person, columns].head(3).round(1).to_string(index=False))
window_start window_end  mean    sd  cosinor_series_acrophase_h
  2025-01-14 2025-01-21 115.6 252.0                        15.0
  2025-01-15 2025-01-22 114.6 252.0                        15.2
  2025-01-16 2025-01-23 125.5 285.3                        14.8
>>> mine = quality["participant_id"] == "demo-005"
>>> print(quality.loc[mine, ["window_start", "n_valid_days", "qc_pass"]].head(3).to_string(index=False))
window_start  n_valid_days  qc_pass
  2025-01-14             7     True
  2025-01-15             7     True
  2025-01-16             7     True
```

Each window runs from its first midnight to the midnight after its last day, so `window_end` is
the day after the window ends. The steps of this person peak at about 3 pm. And here is `demo-001`,
one of the two people whose band has no pulse sensor: the `observed` gate gives its windows a mean,
while the circadian columns, such as `IS`, stay empty.

```python
>>> person = features["participant_id"] == "demo-001"
>>> print(features.loc[person, ["window_start", "mean", "IS"]].head(2).round(1).to_string(index=False))
window_start  mean  IS
  2025-01-13 778.2 NaN
  2025-01-14 794.4 NaN
```

To compute one person's features in Python without saving them, pass their `epochs` to
[`riseup.preprocessing.extract_classical_features`](../reference/api/extract_classical_features.md),
which takes the same settings.

## Where to go next

[Circadian and descriptive features](features/circadian-and-descriptive.md) describes each measure
with its method and publication, the quality checks with their reasons, and every column of the two
tables, with a paragraph you can adapt for a paper's methods section.
[`python -m riseup.run.windowing`](../reference/commands/windowing.md) gives every option of the
command, and [Study design](study-design.md) explains how a study chooses its windows, among its
other choices. [Experiments and models](experiments.md#what-a-model-reads) shows how a model reads a
feature set.
