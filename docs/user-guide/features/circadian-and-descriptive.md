# Circadian and descriptive features

A person's days have a shape: movement rises in the morning, stays up through the day and falls
at night, and the pulse rate follows. A small family of measures describes that daily rhythm, how
strong it is, how alike the days are and how broken up each day is: the cosinor, interdaily
stability, intradaily variability, L5, M10 and relative amplitude, called the *circadian*
features here (circadian: of the 24-hour day). This page describes how RISE UP computes them over
windows of days, with the mathematics of each, together with three *descriptive* features: the
mean, the standard deviation and the coefficient of variation of the signal in each window. The
[Features page](../features.md) introduces windows, feature sets and the settings you choose;
this page is the method, and ends with what to write in a paper.

## What the features describe

| Feature | The question it answers |
|---|---|
| [The cosinor](#the-cosinor): MESOR, amplitude, acrophase, R² | How strong is the 24-hour rhythm, around which level, and when does it peak? |
| [Interdaily stability](#interdaily-stability), IS | Are the days alike? |
| [Intradaily variability](#intradaily-variability), IV | How fragmented is the rhythm within the day? |
| [L5 and M10](#l5-and-m10), with their onsets | How quiet are the quietest 5 hours, how active the most active 10, and when does each begin? |
| [Relative amplitude](#relative-amplitude), RA | How large is the contrast between the two? |
| [Mean, standard deviation, coefficient of variation](#the-descriptive-features) | What is the signal's level in the window, and how much does it vary? |

<figure markdown="span">
  ![Three panels. Top: bars of hourly steps over seven days, each day with a silent night and an uneven active day. Lower left: the average day as 24 bars, with a shaded band over the five hours from 01:00 and another over the ten hours from 09:00. Lower right: the logarithm of the hourly steps against the hour of the day, as small grey dots for every hour of the week and larger dots for the average day, with a cosine curve through them that peaks at 15:48.](../img/features-week.svg)
  <figcaption>One invented participant's first week of hourly steps (top), the average day with its
  least active 5 hours and most active 10 hours (lower left), and the cosinor fitted to the
  logarithm of the steps (lower right).</figcaption>
</figure>

The figure shows where each feature comes from. The top panel is the week as recorded, hour by
hour: IS and IV are computed from these values. The lower left panel is the *average day*, the
mean of each hour of the day over the seven days: L5, M10 and RA are computed from it. The lower
right panel is the cosinor: a cosine curve fitted to the hourly values after a transform, here the
logarithm of one plus the steps.

**On which signals.** Each feature set is computed on one column of the
[`epochs` table](../tables/canonical-tables.md#the-epochs-table), the *signal*, which you name with
`--signal-column`. (An *epoch* is a fixed slice of time, a minute or an hour for example,
summarised by one row of that table.) Interdaily stability and intradaily variability were
defined on hourly activity counts, together with the activity of the most active 10 hours and of
the least active 5 (Witting et al. 1990, p. 565); the runs of consecutive hours used here for
[L5 and M10](#l5-and-m10) are van Someren et al.'s (1996). On a movement signal the circadian
features are read as rest and activity: `enmo`, the acceleration of movement in
*g*, from a research-grade device, or `steps` from a consumer device. RISE UP computes them in
the same way on any other column, such as the pulse rate `hr_avg`, where they describe the daily
rhythm of that signal. One column is refused: `mad` measures how far the samples of an epoch lie
from that epoch's own mean, so its average over an hour is not the `mad` of the hour.

## The steps, in order

```mermaid
flowchart LR
    E["epochs<br/>one signal"] --> C["Ceiling<br/>values above it set to missing"]
    C --> H["Hourly matrix<br/>valid hours of valid days"]
    H --> K["Window checks<br/>valid days, hours of the<br/>average day, clock change"]
    K --> N["IS, IV<br/>from the hourly values"]
    K --> A["L5, M10, RA<br/>from the average day"]
    K --> T["Transform"]
    T --> F["Cosinor<br/>two fits"]
    C --> D["Mean, SD, CV<br/>from the window's epochs"]
    N --> W["windowed_features"]
    A --> W
    F --> W
    D --> W
    K --> Q["window_qc"]
```

Each participant is processed on their own. The signal's hourly values are computed once for the
whole recording, and each window takes the rows of its days. A window is a run of whole calendar
days (`--window-length`, 7 by default), and the next window starts `--window-step-size` days later
(1 by default), so by default successive windows share six of their seven days. A day is the
calendar day of the epochs' `timestamp` as the table stores it, which is local time. The
circadian features are computed only in a window that passes the first two of the
[checks](#the-window-checks); the descriptive features are computed in every window, from the
window's epochs directly.

[`python -m riseup.run.windowing`](../../reference/commands/windowing.md) runs the steps for a
whole dataset and writes a *feature set*: a folder under `features/` holding the two tables
described [below](#what-it-writes) and a `config.json` with every setting used.
[`riseup.preprocessing.extract_classical_features`](../../reference/api/extract_classical_features.md)
runs the same steps on one participant's epochs.
[`riseup.preprocessing.list_feature_sets`](../../reference/api/list_feature_sets.md) lists the
feature sets of a dataset folder, and
[`riseup.preprocessing.read_feature_tables`](../../reference/api/read_feature_tables.md) reads
one back. Six functions compute one measure each from hourly values of your own:
[`compute_is`](../../reference/api/compute_is.md),
[`compute_iv`](../../reference/api/compute_iv.md),
[`compute_l5_m10`](../../reference/api/compute_l5_m10.md),
[`compute_ra`](../../reference/api/compute_ra.md),
[`fit_cosinor_profile`](../../reference/api/fit_cosinor_profile.md) and
[`fit_cosinor_series`](../../reference/api/fit_cosinor_series.md), all in `riseup.preprocessing`.

Each setting below is named by its option of the command. One setting has no option, the share of
a run's hours that L5 and M10 need: the command uses the function's default, and the text says
so. Six settings have no default and must be chosen for each study: the signal, the gap a window
may bridge, the descriptive gate, the hourly wear rule, the ceiling and the cosinor transform.
The [Features page](../features.md) explains how to choose each, and the
[command's page](../../reference/commands/windowing.md) lists every option with its values.

## The hourly matrix

Every circadian measure of a window is computed from one table of numbers, the window's *hourly
matrix*: one row for each of the window's days and one column for each hour of the day. It is
built in four steps.

**The ceiling.** A sensor or an export sometimes writes a value no person could produce, such as
tens of thousands of steps in an hour. With `--max-signal-value`, every value above the ceiling is
treated as a failed measurement and set to missing before anything is computed, for the circadian
and the descriptive features alike; `none` sets no ceiling. The epoch is not dropped: it keeps
its row and its `wear_flag`, so the hour still counts as recorded. Under the wear rule
`flag_or_signal`, described below, a value above the ceiling is no evidence of wear: the epoch is
worn only if its `wear_flag` says so. The setting has no default because the right ceiling
depends on the signal and the epoch length, and no check on wear can see a wrong value. Each
window's row counts the values set to missing (`n_epochs_implausible`).

**The value of an hour.** The epochs are grouped by clock hour. An hour's value is the mean of
the signal over the hour's worn epochs. An hour counts towards the circadian features, and is
called *valid*, when at least half of its epochs whose wear is known are worn
(`--min-wear-fraction-per-hour`, from 0 to 1, 0.5 by default): RISE UP's own setting, not a
published standard. An hour
with no epoch, or none whose wear is known, is not valid. A valid hour whose worn epochs hold no
value is still missing. In an hourly table an hour is one epoch, so the hour is valid when that
epoch is worn, and its value is the epoch's.

**Which epochs are worn** is set by `--hourly-wear-rule`, which has no default. `flag` takes the
[`wear_flag`](../tables/canonical-tables.md#the-three-states-of-wear_flag) column as it is.
`flag_or_signal` also counts as worn an epoch whose signal is above zero, whatever its
`wear_flag`: a step means the wrist moved. It is accepted on a count only, which today means
`steps`, because a continuous signal such as `enmo` is rarely exactly zero, worn or not. It
applies to a participant whose device judged wear in at least one epoch of their whole recording.
For a participant whose `wear_flag` is never known, steps would be the only evidence of wear, every hour of sleep would look unworn,
and the hourly values would describe the waking hours alone, so the rule falls back to `flag`:
that participant has no valid hour and no circadian feature under either rule.

**The valid days.** A day is valid when it holds at least 16 hours of wear
(`--min-valid-hours-per-day`): its wear time is the number of its worn epochs times the epoch
length, not a count of valid clock hours, and the two differ when epochs are shorter than an
hour. Sixteen hours is the default of GGIR (Migueles et al. 2019), an R package for accelerometer
data, for the valid hours a day needs, its `includedaycrit` argument (GGIR configuration
parameters, version 3.4-0). GGIR's documentation
gives the value as a default without a source and for its analysis of accelerometer data; RISE UP
applies it unchanged to every device and signal. In the matrix, an hour that is not valid is
missing, and so is every hour of a day that is not valid: the day keeps its row, with no value in
it. Under `flag_or_signal` the wear time counts the epochs worn by that rule, so a day can be
valid here and not in the [`daily` table](../tables/canonical-tables.md#the-daily-table), which
always reads `wear_flag` alone.

The formulas below use these symbols for the matrix. The formulas can be skipped: each section
says the same thing under "In words".

| Symbol | Meaning |
|---|---|
| $D$; $d = 1, \dots, D$ | the window's days, in calendar order |
| $h = 0, \dots, 23$ | the hour of the day: hour 0 runs from midnight to 01:00 |
| $x_{d,h}$ | the value of day $d$ at hour $h$: the mean of the signal over the hour's worn epochs; missing where the hour or the day is not valid, or where the hour's worn epochs hold no value |
| $O$; $N = \lvert O \rvert$ | the observed pairs $(d, h)$, those holding a value, and their number |
| $n_h$ | the number of days on which hour $h$ is observed |
| $\bar{x}_h$ | the *average day*: the mean of hour $h$ over the days on which it is observed, which are valid days only |
| $\bar{x}$ | the mean of every observed value |
| $x_1, \dots, x_{24D}$ | the same values as one series, day after day, in time order |
| $t_h = h + 0.5$ | the centre of hour $h$, in hours after midnight, where the cosinor places its value |

## The window checks

The fewer a window's days, and the more of their hours are missing, the less its circadian
measures say about the person's rhythm. Three checks decide whether a window's circadian features
can be used, and the
[`window_qc` table](#what-it-writes) records each window's counts and verdict.

- **Enough valid days.** A window gets circadian features only when at least 7 of its days are
  valid (`--min-valid-days-per-window`): RISE UP's own setting, which can be lowered to 5; a
  lower value is refused. A window failing the check has the reason `INSUFFICIENT_VALID_DAYS`.
  With the default of 7 valid days in a 7-day window, a single day that is not valid fails the
  window.
- **Enough hours of the average day.** The window's average day must hold a value in at least 16
  of its 24 hours (`--min-populated-profile-bins`): a two-thirds share, RISE UP's own setting. It
  was chosen by analogy with a two-thirds share in GGIR, whose `includecrit.part6` argument
  sets, at two-thirds by default, the minimum fraction of valid data required for the day and for
  the sleep period in its circadian rhythm analysis (GGIR configuration parameters, version
  3.4-0). GGIR's share is of the valid data within each day's waking time and within each sleep
  period ("for day and spt time", in its documentation's words), a different quantity from the
  hours of the average day, and its documentation does not say on what data the value was chosen;
  RISE UP applies its own check to every device and signal. An hour of the average day is empty
  only when that hour is missing on every valid day of the window, as when a device is charged at
  the same time each day. A window failing the check has the reason `INSUFFICIENT_PROFILE_BINS`.
- **No change of the clocks.** On the day the clocks go forward or back for daylight saving,
  the local day is not 24 hours long, and its hours do not line up with those of the other days.
  With `--timezone` (the time zone the recordings were made in, such as `Europe/London`), a
  window that holds such a day keeps its circadian values but fails, with the reason
  `DST_TRANSITION`. Without `--timezone` the check is not run: `timezone` is empty on the row and
  `dst_affected` is `False`, which then means "not checked", not "no change of the clocks".

A window that fails either of the first two checks has every circadian column empty. A window can
pass both and still have an empty column, where a measure cannot be computed from its values
(every hourly value equal, for example, to within a tolerance of 10⁻¹² in the signal's squared
unit); each section below says when. Where the window length is
below the valid days asked for (`--window-length 3`, say), no window can pass: every window then
has the reason `CIRCADIAN_NOT_APPLICABLE` in place of the first two, and the feature set holds the
descriptive features only.

Filter on `qc_pass` before analysing the circadian features. The descriptive features do not
depend on it.

## The transform before the cosinor

A cosine is symmetric: it spends as long above its middle as below, and rises as far as it falls.
Movement is not. Most hours hold little of it and a few hold a great deal, so a cosine fitted to
the raw values is driven by the few busiest hours. Taking the logarithm first reduces their
weight. `--cosinor-transform` names the transform. It has no default, because a transform is a
statement about the signal's unit:

| Value | What is fitted | Accepted on |
|---|---|---|
| `log_mg_plus_1` | $\log(1000\,x + 1)$: the signal in *g* converted to m*g*, plus one, then the natural logarithm | `enmo` only |
| `log1p` | $\log(x + 1)$: one plus the value, then the natural logarithm | `steps` only |
| `raw` | $x$, unchanged | any signal |

The one added before the logarithm keeps an hour with no movement at 0. `log_mg_plus_1` is the
transform GGIR (version 3.3-2) applies to its acceleration metric before its cosinor. GGIR decides from
the values themselves whether they are in *g* and need converting to m*g*; RISE UP converts
always, since `enmo` is in *g* in the `epochs` table. `log1p` is RISE UP's own, the same
transform without the conversion, chosen for step counts by analogy: no published method sets it.

Three things follow from the transform:

- **Only the cosinor uses it.** IS, IV, L5, M10, RA and the descriptive features are computed on
  the untransformed values.
- **It is applied to each hourly value, before the average day is built.** The mean of the
  logarithms is not the logarithm of the mean, and this order makes the two fits below describe
  the same numbers.
- **The MESOR and the amplitude are in the transformed unit**, and compare only between feature
  sets with the same transform. Under a logarithm the amplitude is a ratio, not a difference: at
  its peak the fitted curve is $e^{2A}$ times its trough, in the quantity whose logarithm was
  taken (the signal plus one, in m*g* for `enmo`). Turning the MESOR back with $e^{M} - 1$ does
  not give the mean level of the signal, because the mean of the logarithms is not the logarithm
  of the mean. The acrophase stays a clock hour. Each row names
  its transform in `cosinor_transform`.

For a count such as `steps`, one more thing depends on the epoch length. An hour's value is the
mean of its worn epochs, not their total: steps per hour in an hourly table, steps per minute at
60-second epochs. L5, M10 and `mean` are then about 60 times smaller from 60-second epochs than
from hourly counts of the same steps, and the cosinor after `log1p` changes in a way that no
factor undoes. This is one reason to compare values only between feature sets of the same epoch
length.

A value below zero cannot be given to a logarithm, and an hourly value below zero is refused with
an error under either logarithm (`enmo` and a step count are never negative).

## The cosinor

How strong is the 24-hour rhythm, and at what time of day does it peak? The cosinor answers by
fitting a cosine curve with a period of 24 hours to the hourly values: the smooth line in the
figure's lower right panel. The model is the single-component cosinor described by Cornelissen
(2014, section "Single-component cosinor"), fitted by least squares:

$$
y = M + \beta_1 \cos\!\left(\frac{2\pi t}{24}\right) + \beta_2 \sin\!\left(\frac{2\pi t}{24}\right) + \varepsilon
$$

$$
A = \sqrt{\beta_1^2 + \beta_2^2}, \qquad
\phi = \frac{24}{2\pi}\,\operatorname{atan2}(\beta_2, \beta_1) \bmod 24, \qquad
R^2 = 1 - \frac{\mathrm{RSS}}{\mathrm{TSS}}
$$

Here $y$ is a value after the [transform](#the-transform-before-the-cosinor) and $t$ its time of
day in hours, $t_h$ for a value of hour $h$. $M$, $\beta_1$ and $\beta_2$ are the three numbers the
fit finds, and $\varepsilon$ is what the curve leaves unexplained. RSS is the sum of the squared
differences between the values and the curve, and TSS the sum of the squared differences between
the values and their mean.

In words: the fitted curve is $M + A\cos\big(2\pi(t - \phi)/24\big)$. The *MESOR* $M$ is the level
the curve swings around, a mean adjusted for the rhythm. The *amplitude* $A$ is half the distance
from the curve's lowest point to its highest. The *acrophase* $\phi$ is the clock hour at which the
curve peaks, from 0 up to but not including 24: 15.8 is 15:48, and midnight is 0. $R^2$, from 0 to
1, is the share of the values' variance that the curve accounts for: what Cornelissen (2014, Figure 2) calls the
"percentage rhythm or proportion of the overall variance accounted for by the fitted model".

RISE UP fits the model twice in each window. The *profile fit* takes the average day of the
transformed values, one point per hour that has a value, at its $t_h$: at most 24 points. The
*series fit* takes every observed value of the window at its $t_h$: up to $24D$ points. When no
hour is missing the two give the same $M$, $A$ and $\phi$; when hours are missing they differ a
little, because the average day counts each hour of the day once, however many days observed it.
Their $R^2$ differ, because averaging the days removes the differences between days before the
curve is fitted: the profile $R^2$ says how close the *average day* is to a cosine, and the series
$R^2$ how much of the variation of the hours *as recorded* the rhythm accounts for. In the figure
they are 0.82 and 0.53. **Report the series $R^2$** (`cosinor_series_r2`) as the goodness of fit.

The model assumes two things. The period is fixed at 24 hours, not estimated from the data. And
the day has the shape of one cosine: a single peak and a single trough, twelve hours apart, each
as broad as the other. Few days look like that. In the figure the person takes no step from 01:00
to 07:00 and is then active through the day and the evening: a flat night and a long active day,
a shape a cosine cannot follow closely, and the series $R^2$ is 0.53. A low $R^2$ or a low amplitude
can therefore mean a rhythm that is not shaped like a cosine, or whose period is not 24 hours,
and not only a weak rhythm. RISE UP computes no test of the rhythm: no p-value, and no test that
the amplitude differs from zero.

How RISE UP computes it:

- **The acrophase is a clock hour.** Cornelissen (2014) writes the model as
  $M + A\cos(2\pi t/\tau + \varphi)$ and expresses the acrophase $\varphi$ as a negative angle in
  degrees from a reference time. RISE UP reports the same quantity as the hour of the fitted peak,
  $\phi = -\varphi \cdot 24/360 \bmod 24$, with local midnight as the reference time.
- **A value sits at the centre of its hour**, because it is a mean over the whole hour. This
  placing is RISE UP's own: Cornelissen (2014) does not say where an averaged observation sits.
- **A fit needs at least 4 values**, one more than the model's three numbers, and values that
  are not all equal. Otherwise the fit's four columns are empty.

GGIR (version 3.3-2) fits the same model with the R package ActCR (version 0.3.0, its function
`ActCosinor`). Besides the unit conversion described [above](#the-transform-before-the-cosinor),
RISE UP's cosinor differs from it in three ways:

- **The values fitted.** GGIR fits the signal epoch by epoch, averaged to one minute where its
  epochs are shorter. RISE UP fits hourly means, the values its other circadian measures use.
- **Where a value sits in time.** ActCR places each value at the end of its epoch; RISE UP places
  an hourly value at the centre of its hour.
- **$R^2$.** ActCR's `ActCosinor` reports no goodness of fit. GGIR computes its own, the squared correlation
  between the values and the fitted curve, which for a least-squares fit with a constant term is
  the same number as $1 - \mathrm{RSS}/\mathrm{TSS}$ on the same values.

## Interdaily stability

Are the days alike? In the figure's top panel, each day rises in the morning and falls at night,
but no two days have the same shape. Interdaily stability (IS) measures how much of the variation
of the hourly values is the same every day.

**Its values are not GGIR's.** GGIR (version 3.3-2, its function `g.IVIS`) computes the same two
formulas, IS and the [intradaily variability](#intradaily-variability) of the next section, on a
different input: it first marks each epoch as inactive or active against its threshold for light
activity (40 m*g* by default), so that its IS and IV describe the hourly share of inactive epochs.
RISE UP computes both on the hourly mean of the signal itself, as the papers did on hourly activity
counts, so do not compare its values with GGIR's.

IS is defined as

$$
\mathrm{IS} = \frac{\sum_{h:\,n_h > 0} n_h\,(\bar{x}_h - \bar{x})^2}{\sum_{(d,h) \in O} (x_{d,h} - \bar{x})^2}
$$

The numerator measures how far the average day $\bar{x}_h$ moves from the overall mean $\bar{x}$,
each hour of the day counted once for each day on which it is observed ($n_h$). The denominator
measures how far every observed value moves from that mean.

In words: IS is the share of the variance of the hourly values that the average day accounts for.
It runs from 0 to 1, and it is 1 when every day repeats the average day exactly. A short window
does not reach 0: van Someren et al. (1999, p. 509) note that IS "varies between zero for Gaussian
noise and 1 for perfect IS" and that "values around zero are reached only for lengthy data sets".
(Gaussian noise: values drawn at random, each independent of the hour and of the others, so with
no rhythm at all.) For such noise the formula gives $(K - 1)/(N - 1)$ on average, with $K$ the
number of hours of the average day that hold a value: about 0.14 for 7 complete days (23/167),
0.19 for 5 complete days, and 0.21 for 7 days that each miss 8 hours at scattered times. So the
value that means "no rhythm" rises as a window holds fewer observed hours: compare IS between
windows of the same length and of like coverage.

How RISE UP computes it. The formula is that of Witting et al. (1990, p. 565, formula 1), who
defined IS on hourly activity counts, repeated by van Someren et al. (1996, 1999):
$N \sum_h (\bar{x}_h - \bar{x})^2 \,/\, \big(24 \sum_i (x_i - \bar{x})^2\big)$. When every hour is
observed, $n_h = D$ and $N = 24D$, and RISE UP's form equals it. The papers do not say how to
compute IS once hours are missing. Counting each hour of the day by its own number of
observations, $n_h$, is RISE UP's own rule: it keeps IS a share of variance, between 0 and 1,
however the missing hours fall. The paper's form gives every hour of the day the same weight, and
can exceed 1 when the same hours are missing on several days, as when a device is taken off at
night.

GGIR's function `g.IVIS` (version 3.3-2), given the same hourly values and no threshold, differs
when hours are missing: it takes $\bar{x}$ as the mean of the 24 values of the average day, and it
keeps the paper's factor $N/24$.

## Intradaily variability

How fragmented is the rhythm? A person who is active by day and still by night changes level
twice a day; one who dozes by day and is restless at night changes level many times. Intradaily
variability (IV) compares the changes from one hour to the next, the jumps between neighbouring
bars in the figure's top panel, with the overall variation:

$$
\mathrm{IV} = \frac{\dfrac{1}{\lvert P \rvert} \displaystyle\sum_{i \in P} (x_{i+1} - x_i)^2}{\dfrac{1}{N} \displaystyle\sum_{(d,h) \in O} (x_{d,h} - \bar{x})^2}
$$

$P$ holds each position $i$ of the series at which $x_i$ and the next hour $x_{i+1}$ are both
observed, and $\lvert P \rvert$ is their number.

In words: IV is the mean squared change between successive hours, divided by the variance of the
hourly values. It is 0 or more. van Someren et al. (1999, p. 509) give its
landmarks: "near zero for a perfect sine wave" and "about 2 for Gaussian noise". Higher means more
fragmented.

How RISE UP computes it. The formula is that of Witting et al. (1990, p. 565, formula 2), on
hourly activity counts:
$N \sum_{i \ge 2} (x_i - x_{i-1})^2 \,/\, \big((N - 1) \sum_i (x_i - \bar{x})^2\big)$.
When nothing is missing, $\lvert P \rvert = N - 1$ and RISE UP's form equals it. The differences
run across midnight, from hour 23 of one day to hour 0 of the next, as the formula's index runs
over the whole recording. The papers do not say what to do at a missing hour. RISE UP takes a
difference only between two observed hours that follow each other, never across a missing hour or
a missing day, and divides by the number of differences taken: RISE UP's own rule. GGIR's
function `g.IVIS` (version 3.3-2), given the same hourly values and no threshold, also drops a
difference next to a missing hour, but keeps the factor $N - 1$.

## L5 and M10

How quiet is the quietest part of the day, how active the most active part, and when does each
begin? L5 is the level of the least active 5 hours of the average day and M10 that of the most
active 10 hours: the two shaded bands in the figure's lower left panel. For a run of $w$ hours
starting at hour $s$:

$$
m_w(s) = \frac{1}{\lvert H_w(s) \rvert} \sum_{h \in H_w(s)} \bar{x}_{h \bmod 24}, \qquad
\mathrm{L5} = \min_{s} m_5(s), \qquad
\mathrm{M10} = \max_{s} m_{10}(s)
$$

$H_w(s)$ holds the hours among $s, s + 1, \dots, s + w - 1$ at which the average day has a value,
and $s$ runs from 0 to 23. A run counts only when at least half of its hours, rounded up, have a
value: 3 of 5, or 5 of 10.

In words: slide a 5-hour run and a 10-hour run round the average day, and take the lowest 5-hour
mean and the highest 10-hour mean. Both are in the signal's own unit. `L5_onset` and `M10_onset`
are the starting hour $s$ of the two runs, a whole clock hour from 0 to 23.

How RISE UP computes it. The definition is that of van Someren et al. (1996): L5 is "the mean of
the 5-hour period with the lowest activity level in the average 24-hour pattern" (p. 261) and M10
"the mean of the 10-hour period with the highest activity level" in the average day (p. 262).
RISE UP reads a period as a run of consecutive hours. The papers define no onset and do not say
whether a period may span midnight, and three rules are RISE UP's own:

- **A run may span midnight** ($h \bmod 24$ in the formula): a run starting at 22:00 continues to
  03:00.
- **Half a run is enough**: the share of a run's hours that must hold a value, 0.5, is RISE UP's
  setting.
- **Among runs whose means are equal, the earliest starting hour is taken**, counted from midnight.
  This matters for counts such as `steps`: where a person takes no step
  from 23:00 to 06:00, the runs starting at 23:00, 00:00 and 01:00 all have a mean of 0, L5 is 0,
  and `L5_onset` is 0, midnight, not 23. In the figure the average day holds no step from 01:00
  to 07:00, the runs starting at 01:00 and 02:00 both have a mean of 0, and `L5_onset` is 1.
  Two means count as equal when they differ by no more than the rounding of their sums: by
  $10^{-12}$ of the average day's largest absolute value or less.

GGIR (version 3.3-2, its function `g.getM5L5`) differs in six ways. By default it looks for the
least and the most active 5 hours, and for M10 only if asked. It slides its run in steps of 10
minutes over the epoch values, where RISE UP slides in whole hours over hourly means. Its runs on
the average day do not pass midnight. It takes the plain mean of the values it is given, so a single missing value
leaves it with no L5 and no M5 at all, where RISE UP averages the hours a run has. Among tied
runs, its analysis of a calendar day takes the middle one, and its circadian analysis the first,
as RISE UP does. And it adds 24 to an L5 onset that falls before noon.

## Relative amplitude

How large is the contrast between the active and the quiet part of the day? Relative amplitude
(RA) compares the two bands of the figure's lower left panel:

$$
\mathrm{RA} = \frac{\mathrm{M10} - \mathrm{L5}}{\mathrm{M10} + \mathrm{L5}}
$$

M10 and L5 are the two values of the section above, those on the same row of the table.

In words: the difference between the most active 10 hours and the least active 5, as a share of
their sum. For a signal that is never negative and an average day with a value in every hour, RA
runs from 0, no contrast, to 1. Where hours of the average day are missing, each run is averaged
over the hours it has, M10 can fall below L5, and RA below 0; the check on the hours of the
average day limits how many can be missing. The formula is that of van Someren et al. (1999,
p. 509).

How to read a value. RA depends on where the signal's zero lies, so it compares only within one
signal. A pulse rate never comes near 0, and its RA is small: 0.14 for the person of the figure,
whose pulse rate averages 62 beats a minute in the quietest 5 hours and 81 in the most active 10.
**RA is exactly 1 whenever L5 is 0** and M10 is above 0. A night with five hours without a step
makes L5 0, so on `steps` RA is then 1 and says only that the quietest 5 hours held no step: in
the [demo dataset below](#an-example), that is so in 95 % of the windows that pass the checks. RA
is empty when M10 and L5 add up to 0 or less.

## The descriptive features

The three descriptive features summarise the window's epochs directly, without the hourly matrix:
`mean` is their mean, `sd` their standard deviation, computed with $n - 1$ in the denominator by
scikit-digital-health (version 0.17.15), and `cv`, the coefficient of variation, is `sd` divided
by `mean`. All
three use the untransformed values, after the ceiling.

`--descriptive-gate` says which epochs enter, and has no default. `worn` takes the epochs whose
`wear_flag` is `True`. `observed` takes every epoch that holds a value and whose `wear_flag` is
not `False`, so a device that cannot tell wear still gives a mean over the whole day. They are
computed in every window, whatever its checks say: a window with wear on three of its seven days
has a `mean`, of those days' epochs. Use `coverage_fraction`, or the counts in `window_qc`, to
decide which windows hold enough data for your question.

## What it writes

A feature set holds two tables with one row per participant and window. A window's row in one
table and its row in the other share `participant_id`, `window_start` and `window_end`.

`windowed_features`, the values:

| Column | Type | Unit | Holds | Empty when |
|---|---|---|---|---|
| `participant_id` | `string` | | the participant | never |
| `session_id` | `string` | | the session the window's epochs belong to | the window's epochs come from more than one session, or the recording has no session name |
| `window_start` | `datetime64[ns]` | local time | midnight at the start of the window's first day | never |
| `window_end` | `datetime64[ns]` | local time | midnight at the end of the window's last day: the window covers the times from `window_start` up to, not including, `window_end` | never |
| `coverage_fraction` | `float64` | 0 to 1 | the window's valid hours as a share of all its hours (168 in a 7-day window), counting the valid hours of every day, valid or not | never |
| `source` | `string` | | the study and the device, copied from `epochs` | never |
| `cosinor_profile_mesor`, `cosinor_series_mesor` | `float64` | the transformed unit | the MESOR of the [cosinor](#the-cosinor) fitted to the average day (`profile`) and to every hourly value (`series`) | the window fails the valid-days or the average-day check; the fit has fewer than 4 values, or all its values are equal |
| `cosinor_profile_amplitude`, `cosinor_series_amplitude` | `float64` | the transformed unit | the amplitude of each fit, 0 or more | as the MESOR |
| `cosinor_profile_acrophase_h`, `cosinor_series_acrophase_h` | `float64` | clock hour, from 0 up to but not including 24 | the acrophase of each fit: the time of the fitted peak | as the MESOR |
| `cosinor_profile_r2`, `cosinor_series_r2` | `float64` | 0 to 1 | the $R^2$ of each fit; report the `series` one | as the MESOR |
| `cosinor_transform` | `string` | | the [transform](#the-transform-before-the-cosinor) the set was computed with | never |
| `IS` | `float64` | 0 to 1 | [interdaily stability](#interdaily-stability) | the window fails the valid-days or the average-day check; every hourly value is equal |
| `IV` | `float64` | 0 or more | [intradaily variability](#intradaily-variability) | the window fails either check; every hourly value is equal; no two observed hours follow each other |
| `L5`, `M10` | `float64` | the signal's unit | the mean of the [least active 5 hours and of the most active 10](#l5-and-m10) of the average day | the window fails either check; no 5-hour run, or no 10-hour run, has half its hours |
| `L5_onset`, `M10_onset` | `float64` | clock hour, 0 to 23 | the hour at which each run begins | as `L5` and `M10` |
| `RA` | `float64` | 0 to 1 for a signal that is never negative, when the average day has every hour | [relative amplitude](#relative-amplitude) | `L5` and `M10` are empty, or add up to 0 or less |
| `mean` | `float64` | the signal's unit | the mean of the window's epochs that pass the [descriptive gate](#the-descriptive-features) | no epoch passes the gate with a value |
| `sd` | `float64` | the signal's unit | their standard deviation | fewer than two epochs pass the gate with a value |
| `cv` | `float64` | ratio | `sd` divided by `mean` | `sd` is empty, or `mean` is 0 |

`window_qc`, the checks, with the settings repeated on every row so that a row explains itself:

| Column | Type | Unit | Holds | Empty when |
|---|---|---|---|---|
| `participant_id`, `session_id`, `window_start`, `window_end`, `source` | | | as in `windowed_features` | as in `windowed_features` |
| `length_days`, `step_size_days` | `int64` | days | the window length and the step between windows | never |
| `min_wear_fraction_per_hour` | `float64` | 0 to 1 | the setting: the worn share a valid hour needs | never |
| `min_valid_hours_per_day` | `int64` | hours | the setting: the wear time a valid day needs | never |
| `min_valid_days_per_window` | `int64` | days | the setting: the valid days a window needs | never |
| `min_populated_profile_bins` | `int64` | hours | the setting: the hours of the average day that must hold a value | never |
| `n_hours_total` | `int64` | hours | the window's hours: 24 times its days | never |
| `n_valid_hours` | `int64` | hours | its valid hours, over every day | never |
| `valid_hours_fraction` | `float64` | 0 to 1 | `n_valid_hours` divided by `n_hours_total`: the same number as `coverage_fraction` | never |
| `n_days_total` | `int64` | days | the window's days | never |
| `n_valid_days` | `int64` | days | its valid days | never |
| `n_populated_profile_bins` | `int64` | hours | the hours of the average day that hold a value, of 24 | never |
| `n_epochs_implausible` | `int64` | count | the window's epochs whose value was above the ceiling and set to missing | never (0 with no ceiling) |
| `timezone` | `string` | | the time zone given with `--timezone` | none was given, so the clocks were not checked |
| `n_dst_transition_days` | `int64` | days | the window's days on which the clocks changed | never (0 when not checked) |
| `dst_affected` | `bool` | | whether the window holds such a day | never (`False` when not checked) |
| `qc_pass` | `bool` | | whether the window passed every check | never |
| `qc_fail_reasons` | `string` | | the checks failed, separated by commas: `INSUFFICIENT_VALID_DAYS`, `INSUFFICIENT_PROFILE_BINS`, `DST_TRANSITION`, `CIRCADIAN_NOT_APPLICABLE` | never (an empty text when the window passed) |

## An example

The study demo is a practice dataset of 20 invented people, each recorded for several months with
a wristband that reports hourly steps and, for 18 of them, pulse rate. Make it, then compute two
feature sets, one on the steps and one on the pulse rate:

```bash
python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
python -m riseup.run.windowing --data-root riseup-demo-study --signal-column steps,hr_avg --max-gap-days 1 --descriptive-gate observed --hourly-wear-rule steps=flag_or_signal,hr_avg=flag --max-signal-value none --cosinor-transform steps=log1p,hr_avg=raw
```

The [Features page](../features.md) explains each of these settings. `--max-signal-value none`
suits the demo alone: its steps are invented and hold no
impossible value, whereas real step counts take a ceiling above what anyone can walk in an hour.

Each feature set is a folder named after its epoch length, window length, step and signal. The
first window of the participant of the figure, on steps:

```python
>>> from riseup.preprocessing import read_feature_tables
>>> tables = read_feature_tables("riseup-demo-study", "E3600_L7_S1_steps", participant_ids=["demo-006"])
>>> first = tables["windowed_features"].iloc[0]
>>> print(first["window_start"], "to", first["window_end"])
2025-01-22 00:00:00 to 2025-01-29 00:00:00
>>> first[["IS", "IV", "L5", "L5_onset", "M10", "M10_onset", "RA"]].astype(float).round(2)
IS             0.45
IV             1.35
L5             0.00
L5_onset       1.00
M10          977.77
M10_onset      9.00
RA             1.00
Name: 0, dtype: float64
>>> first[["cosinor_series_mesor", "cosinor_series_amplitude", "cosinor_series_acrophase_h"]].astype(float).round(2)
cosinor_series_mesor           3.87
cosinor_series_amplitude       3.36
cosinor_series_acrophase_h    15.80
Name: 0, dtype: float64
>>> first[["cosinor_series_r2", "cosinor_profile_r2"]].astype(float).round(2)
cosinor_series_r2     0.53
cosinor_profile_r2    0.82
Name: 0, dtype: float64
```

These are the numbers of the figure. The average day accounts for a little under half of the
variance of the week's hourly steps (IS 0.45). The least active 5 hours begin at 01:00 and hold
no step, so L5 is 0 and RA is 1. The fitted curve peaks at 15:48 (15.80), and its MESOR and
amplitude are logarithms of steps, not steps.

The checks of every window of the dataset:

```python
>>> checks = read_feature_tables("riseup-demo-study", "E3600_L7_S1_steps", tables=["window_qc"])["window_qc"]
>>> len(checks), int(checks["qc_pass"].sum())
(2420, 1749)
>>> checks["qc_fail_reasons"].value_counts()
qc_fail_reasons
                                                     1749
INSUFFICIENT_VALID_DAYS                               407
INSUFFICIENT_VALID_DAYS,INSUFFICIENT_PROFILE_BINS     264
Name: count, dtype: Int64
```

Of 2,420 windows, 1,749 pass. The 264 that fail both checks belong to the two participants whose
wristband has no pulse sensor, so that wear is never known: they have no circadian feature, and a
`mean`, `sd` and `cv` in every window, because this feature set uses the `observed` gate.

## How to read the values

**Clock hours lie on a circle.** The acrophase and the two onsets are times of day: 23.5 and 0.5
are an hour apart, not 23 hours. Do not average them or compare them with ordinary arithmetic:
the mean of 23.5 and 0.5 is midnight, and the arithmetic mean says noon. Use circular statistics,
which treat the hour as an angle.

**Compare within one feature set.** Every value depends on the signal, the epoch length, the
device, and for the cosinor the transform. An IS of steps is not an IS of pulse rate; an M10 of
`enmo` in *g* is not an M10 of steps; a MESOR after `log1p` is not a MESOR of raw values. Compare
values that share `source`, epoch length, signal and transform, which is what one feature set of
one device holds.

**On step counts, read L5 and RA with care.** Where the average day has five hours in a row
without a step, as a night's sleep gives, L5 is 0, its onset is the earliest hour, counted from
midnight, from which five hours are empty, and RA is 1. The three then say little about the
person. IS, IV, M10 and the cosinor do not have this limit.

**A window's verdict is about coverage, not about values.** `qc_pass` says the window had enough
worn hours on enough days. It cannot see a wrong value: that is what the ceiling is for.

**A window can pass without its nights.** Under the default settings a day worn for 16 hours is
valid and an average day with 16 hours passes, so a device taken off every night for 8 hours
gives windows whose `qc_pass` is `True`. L5, RA, the MESOR, the amplitude and IS then describe
the worn hours only: L5 is the quietest part of the waking day, not of the night.
`n_populated_profile_bins` says how many hours of the average day hold a value, and
`n_valid_hours` and `valid_hours_fraction` how much of the window does; filter on them where
your question needs the whole day.

## In the dashboard

The dashboard draws a participant's features in the Explore tab, under Recording, in the Features
view: choose a feature set and up to four features, and each is drawn in its own panel, one point
per window. Under the panels, a lane marks every window, coloured by whether it passed the checks
or which check it failed, and a window holding a change of the clocks is drawn hollow. Three
sections open below the figure: "What these measures are", "The numbers, window by window" and
"How this set was computed".

## For your methods section

Adapt this paragraph, replacing each `{placeholder}` with the value in the feature set's
`config.json`, the file beside the two tables that records every setting, and keeping each
bracketed phrase only where it applies. `config.json` records no RISE UP version: take
`{version}` from the dataset's [build record](../tables/canonical-tables.md#the-build-record)
(`wearables/_BUILD.json`), which gives the version that built the tables. If you computed the
features after upgrading RISE UP, give the version you computed them with, which no file
records.

| Placeholder | Key in `config.json` |
|---|---|
| `{version}` | `riseup`, under `software`, in the build record |
| `{signal}` | `signal_column`: name the measurement, such as "step counts" for `steps` |
| `{epoch length}` | `epoch_length_s` |
| `{window length}`, `{step}` | `length`, `step_size` |
| `{gap}` | `max_gap_days` |
| `{ceiling}` | `max_signal_value`: drop the phrase when it is `null` |
| `{wear share}` | `min_wear_fraction_per_hour`, as a percentage |
| `{valid hours}` | `min_valid_hours_per_day` |
| `{valid days}` | `min_valid_days_per_window` |
| `{average-day hours}` | `min_populated_profile_bins` |
| `{time zone}` | `timezone`: drop the phrase when it is `null` |
| `{transform}` | `cosinor_transform`: "log(x + 1)" for `log1p`, "log(x + 1), with x in m*g*" for `log_mg_plus_1`; drop the phrase for `raw` |

Keep the phrase on sessions where `respect_sessions` is `true`, the phrase on positive counts
where `hourly_wear_rule` is `flag_or_signal`, and of the two
phrases on the descriptive features the first where `descriptive_gate` is `worn`, the second where
it is `observed`. The paragraph reports the series fit; if you analyse the `cosinor_profile`
columns, say that the cosine was fitted to the average day.

> Circadian and descriptive features were computed with RISE UP {version} from {signal} in
> {epoch length}-s epochs, over windows of {window length} days starting every {step} days; no window spanned a
> run of more than {gap} days without recording[ or two recording sessions]. [Values above
> {ceiling} were treated as failed measurements and set to missing.] For the circadian measures, the signal was
> averaged within each clock hour over the worn epochs[, an epoch with a positive count being
> taken as worn]. An hour was used when at least {wear share} % of its epochs with known wear were
> worn, and a day when its wear time was at least {valid hours} h. Circadian measures were
> computed in windows with at least {valid days} such days and a value in at least {average-day
> hours} of the 24 hours of the average day[; windows that included a daylight-saving change of
> the clocks ({time zone}) were excluded]. Interdaily stability and intradaily variability
> (Witting et al., 1990) were computed from the hourly values, weighting each hour of the day by
> its number of observations and taking successive differences only between observed adjacent
> hours. L5 and M10 were the lowest mean of 5 consecutive hours and the highest mean of 10
> consecutive hours of the average day (van Someren et al., 1996), searched across midnight, and
> relative amplitude was (M10 − L5)/(M10 + L5) (van Someren et al., 1999). A cosine with a 24-h
> period was fitted by least squares to the hourly values[ after the transform {transform}]
> (single-component cosinor; Cornelissen, 2014), giving the MESOR, the amplitude, the acrophase as
> a clock time and R². The mean, standard deviation and coefficient of variation of the epoch
> values were computed in every window, [over the worn epochs] [over the epochs holding a value
> and not classified as not worn].

The sentence on the clocks is true only if you left out the windows whose `qc_pass` is `False`,
as the paragraph assumes for the other two checks.

## References

The methods:

- Cornelissen G (2014) Cosinor-based rhythmometry. *Theor Biol Med Model* 11:16.
  [doi:10.1186/1742-4682-11-16](https://doi.org/10.1186/1742-4682-11-16)
- Di J, Zipunnikov V. *ActCR*: extract circadian rhythms metrics from actigraphy data. R
  package, version 0.3.0.
  [github.com/junruidi/ActCR](https://github.com/junruidi/ActCR)
- GGIR, version 3.3-2: the source code of the R package, read for its functions `g.IVIS`,
  `g.getM5L5` and `cosinor_IS_IV_Analyses`.
  [github.com/wadpac/GGIR](https://github.com/wadpac/GGIR)
- GGIR configuration parameters, version 3.4-0: the documentation of each argument of the R
  package GGIR and its default.
  [wadpac.github.io/GGIR/articles/GGIRParameters.html](https://wadpac.github.io/GGIR/articles/GGIRParameters.html)
- Migueles JH, Rowlands AV, et al. (2019) GGIR: a research community–driven open source R
  package for generating physical activity and sleep outcomes from multi-day raw accelerometer
  data. *J Meas Phys Behav* 2(3).
  [doi:10.1123/jmpb.2018-0063](https://doi.org/10.1123/jmpb.2018-0063)
- van Someren EJW et al. (1996) Circadian rest-activity rhythm disturbances in Alzheimer's
  disease. *Biol Psychiatry* 40:259–270.
  [doi:10.1016/0006-3223(95)00370-3](https://doi.org/10.1016/0006-3223(95)00370-3)
- van Someren EJW et al. (1999) Bright light therapy: improved sensitivity to its effects on
  rest-activity rhythms in Alzheimer patients by application of nonparametric methods.
  *Chronobiol Int* 16:505–518.
  [doi:10.3109/07420529908998724](https://doi.org/10.3109/07420529908998724)
- Witting W et al. (1990) Alterations in the circadian rest-activity rhythm in aging and
  Alzheimer's disease. *Biol Psychiatry* 27:563–572.
  [doi:10.1016/0006-3223(90)90523-5](https://doi.org/10.1016/0006-3223(90)90523-5)

The library that implements them:

The circadian measures are RISE UP's own code. The standard deviation is computed by
scikit-digital-health, version 0.17.15: Adamowicz L, Christakis Y, Czech MD, Adamusiak T (2022)
SciKit Digital Health: Python package for streamlined wearable inertial sensor data processing.
*JMIR mHealth uHealth* 10:e36762. [doi:10.2196/36762](https://doi.org/10.2196/36762)
