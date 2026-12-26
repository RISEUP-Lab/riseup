# Accelerometer

An accelerometer measures acceleration along three axes, many times a second. At rest it reads
gravity alone, 1 *g* pointing down; when the wrist moves, movement adds to it. From that one
signal come most of the things a study wants to know about behaviour: how much a person moved,
whether they were wearing the device at all, and when they slept. That is why the accelerometer
leads RISE UP's processing. Its pipeline sets the epochs (the fixed slices of time, a minute by
default) that every other sensor is summarised into, and it alone decides whether the device was
worn and whether the person was asleep.

The same pipeline runs for every device that records raw acceleration: the
[Axivity AX3 and AX6](../devices/axivity.md), the [Empatica E4](../devices/e4.md) and the
[Empatica EmbracePlus](../devices/eplus.md). This page describes each step in the order it runs,
with the method, the library that implements it, the settings RISE UP uses and where they differ
from the library's defaults. It ends with a paragraph you can adapt for the methods section of a
paper.

## The steps, in order

```mermaid
flowchart LR
    S["Samples<br/>as recorded"] --> R["Regular clock"]
    R --> C["Calibration"]
    C --> W["Non-wear"]
    W --> E["Movement<br/>per epoch"]
    W --> P["Sleep period<br/>each night"]
    P --> K["Asleep or awake<br/>each minute"]
    E --> T["epochs"]
    K --> T
    K --> N["intervals"]
    T --> H["hourly epochs"]
    T --> D["daily"]
```

Each step runs once per *session*, one deployment of the device on a participant, so a
calibration, a non-wear decision or a night never mixes two deployments. Before anything is
changed, a plausibility check measures the signal as it was read (samples out of order, axes held
at the sensor's limits, temperatures outside 10–45 °C) and records the counts in the
participant's [*quality record*](../tables/canonical-tables.md#the-quality-records), the file of
checks a build writes for each participant under `wearables/qc/`; it changes nothing.

Most of the work is done by
[scikit-digital-health](https://github.com/pfizer-opensource/scikit-digital-health) (`skdh`), a
library maintained by Pfizer's digital health team that implements the published methods below. The
settings named on this page are options of each device's command, such as
[`python -m riseup.run.e4`](../../reference/commands/e4.md); all of them are recorded in the
dataset's [*build record*](../tables/canonical-tables.md#the-build-record), `wearables/_BUILD.json`.

**Settings are checked before any work.** A setting that cannot work would otherwise fail deep
inside a library, or be read in some other way without a word: a temperature range whose lowest
end is above its highest, for example, would leave `temp_avg` empty in every epoch. So each of
the accelerometer's functions below, from `resample_to_uniform` to `aggregate_sleep_episodes`,
checks its settings before it reads a sample. It refuses a setting of the wrong type or out of
range (a sampling rate of 0, say), or an option passed on to scikit-digital-health that the
library does not take, with a message naming the setting, its value and what is allowed. A
build checks them all before it reads a recording: each device's command as it reads its options
(exit code 2), and [`extract_canonical_tables`](../../reference/api/extract_canonical_tables.md)
before its first file. The
functions that take the signal refuse an array that does not hold one value for each of its
times. And the three whose results follow the clock (`resample_to_uniform`, `epoch_raw_signal`
and `detect_sleep`) refuse times that carry a time zone: RISE UP keeps every time as the
wearer's local clock time, without a zone, because the epochs, the days and the nights follow
that clock. Convert such times to the wearer's local time and drop the zone before calling them;
the commands give them local times already.

## A regular clock

A device's clock wanders a little, so its samples are not exactly evenly spaced, and the
methods that follow assume they are. RISE UP first puts each session on a uniform clock at its
nominal sampling rate: each tick of the new clock takes the nearest recorded sample, provided no
other tick lies between the two and the sample is no more than a second away, and nothing is
interpolated. A tick with no sample near it stays empty, so a real gap in the recording stays a
gap, and a sample with a missing value is dropped, leaving a gap too. A recording already evenly
spaced keeps its own times, losing only such samples. This is RISE UP's own code
([`riseup.preprocessing.sensors.accelerometer.resample_to_uniform`](../../reference/api/accelerometer.resample_to_uniform.md)),
following the rule used by actipy. Setting: `--resample-hz` (`nominal` by default; a number, or
`off`).

## Calibration

An accelerometer's axes drift from their factory calibration, and a sensor that reads 1.02 *g* at
rest adds a false 0.02 *g* of "movement" to every minute. Autocalibration corrects this using the
recording itself (van Hees et al. 2014). It finds the moments the device lay still: 10-second
windows in which every axis's standard deviation is below 13 m*g*. A still device measures gravity
alone, so the method fits an offset and a scale for each axis that bring those still readings onto
a sphere of radius 1 *g*. On the Axivity, whose temperature channel measures the device itself,
the fit also corrects for temperature; on the E4 and the EmbracePlus, whose channel measures the
skin, it does not.

The 13 m*g* comes from the paper, which set it just above the noise of the one device it used, a
GENEActiv, whose readings at rest vary by about 10 m*g*. scikit-digital-health's documentation
notes that the value will likely change between devices, and suggests about 1.2 times a device's
noise measured on a bench. RISE UP uses 13 m*g* on every device, the value the method was
published with and the library's default. No command option changes it; in Python, RISE UP's
calibration function (named at the end of this section) takes another value as `sd_criteria`, and so
does
[`riseup.preprocessing.extract_canonical_tables`](../../reference/api/extract_canonical_tables.md)
through its `calibration_kwargs`.

A fit needs readings from several positions, because from one position alone an offset cannot be
told from a scale. So a fit is made only when the still readings reach beyond +0.3 *g* and below
−0.3 *g* on every axis (the paper's ±300 m*g*; scikit-digital-health's `sphere_crit`). How well a
fit worked is its *calibration error*, the mean distance of the still readings from 1 *g*. A fit
*meets the target* when it brings that error below 0.01 *g* and below the error before it. The
paper chose 0.01 *g* as close to the resolution of its device's data and a realistic target.

The fit is scikit-digital-health's (`skdh.preprocessing.CalibrateAccelerometer`), with its own
criteria. As in van Hees et al. (2014), it starts with the first 72 hours of each session's data,
and adds 12 hours at a time until a fit meets the target or the session is used up. The hours count
the samples recorded, so a gap in a session adds none. The 72 hours is the paper's and
scikit-digital-health's default, and RISE UP keeps it on every device. GGIR, the method's reference
implementation in R, reads 168 hours by default (GGIR configuration parameters, version 3.4-0). It
changed its default to 168 hours in its version 3.0-10 (GGIR NEWS, version 3.0-10), because more
data gives a better model (GGIR issue #1101). `--calibration-min-hours`
changes the 72; scikit-digital-health uses the value rounded up to the next multiple of 12 hours,
and at least 12 (24 stays 24, 30 becomes 36, 0 becomes 12), and the build record keeps the value
given.

A session holding less than 72 hours is fitted once, on all its data, provided it holds at least
12 hours; a session holding less than 12 hours is not calibrated. van Hees et al. (2014) fit all of
a recording shorter than 72 hours, but considered only recordings of at least 24 hours; the
12-hour floor is the one scikit-digital-health's documentation gives. The library's code, though,
leaves any session holding less than 72 hours uncalibrated, so RISE UP runs the loop around the
library's fit itself. The sessions of an Empatica E4, which records for about two days on one
charge, are therefore fitted on all their data.

RISE UP adds two safeguards. Only still windows whose magnitude lies between 0.5 and 1.5 *g* enter
the fit, so an axis stuck near its limit does not pull it. And a fit that would change any axis's
scale by more than 0.2 is never applied, whatever its error: judged by its error alone, a fit can
bring the still readings near 1 *g* by shrinking the axes until the signal is flat, and the bound
refuses such a result whatever caused it.

**When no stretch gives a fit that meets the target with every scale within the bound**, the last
fit, on all of the session's data, decides. It is applied if it could be made, keeps every scale
within the bound and did not raise the calibration error, and the quality record marks it as not
meeting the target. Otherwise it is dropped and the session is used as recorded. The test on the
error is the rule of van Hees et al. (2014), who replaced a correction by none only when it raised
the error, to avoid a negative influence of autocalibration on the data, and of GGIR (Migueles et
al. 2019), which applies such a fit and reports its error: a fit that lowered the error, even short
of 0.01 *g*, brings the still readings nearer 1 *g* than no correction does. scikit-digital-health's
own code drops every such fit. The bound on the scales is RISE UP's, as above.

So a session is calibrated, by a fit that met the target or by a last fit that did not; or it is
not calibrated, because it held less than 12 hours, or because its last fit could not be made,
changed a scale by more than 0.2 or raised the error. A session that is not calibrated is used as
recorded. The quality record says which for each session: `calibrated`; `calibration_target_met`,
`false` for a last fit applied short of the target; and `calibration_rejected_reason`, `sphere`
(no fit could be made), `gain` (a scale beyond the bound) or `error` (the fit raised the error).
It also gives the hours the fit read and its error before and after.
RISE UP's function is
[`riseup.preprocessing.sensors.accelerometer.calibrate`](../../reference/api/accelerometer.calibrate.md).

## Non-wear

A device on a table reads as a person lying perfectly still, so non-wear must be found before
anything is measured. The method looks at hour-long windows, stepped every quarter of an hour: an
axis is still when its standard deviation is below 13 m*g* and its range below 67 m*g*, and a window
with at least two still axes is not worn. Short worn stretches between long non-worn ones are then
reclassified as not worn (a worn run of up to 3 hours that is less than 80 % of the non-wear around
it, or of up to 6 hours that is less than 30 %), as is a session's first worn stretch if it lasts 3
hours or less. This is scikit-digital-health's rule
(`skdh.preprocessing.AccelThresholdWearDetection`), with its own defaults, and its parts come from
different sources. The windows and the reclassification are the scheme of van Hees et al. (2013).
The 13 m*g* standard deviation is the threshold of da Silva et al. (2014), who paired it with a
range of 50 m*g*. The 67 m*g* range is the library's own value, which its documentation reports
finding for several GENEActiv accelerometers in a bench test, and for which it cites no
publication. Both values therefore come from one brand of device: the library's documentation
says the 13 m*g* was observed for GENEActiv devices in motionless bench tests and "will likely
depend on the brand of accelerometer being used". RISE UP applies both unchanged on every device,
the Axivity, the E4 and the EmbracePlus included.

<figure markdown="span">
  ![One invented participant's 41-hour E4 recording: movement above, skin temperature below, with the minutes classified as asleep and as not worn shaded.](../img/demo-recording.svg)
  <figcaption>One invented participant's E4 recording, one row per minute. Blue marks the minutes
  scored asleep, grey those classified as not worn.</figcaption>
</figure>

One property of the rule is visible in the figure. The device was off from about 13:10 to 16:10,
but the grey band ends about an hour early. Each quarter of an hour is judged by the hour-long
window that begins with it, and a window that reaches past the end of the off period already holds
movement, so the last 45 to 60 minutes of an off period read as worn (45 when the off period ends
on a quarter-hour boundary of the session, up to 60 otherwise; the quarters are counted from the
session's first sample, not from the clock).

A session shorter than the hour-long window cannot be judged by this rule, and is *set aside*: left
out, named in a warning and in its participant's quality record (`sessions_set_aside`, with the
reason), while the participant's other sessions are processed. A participant with no session left
is refused. At their defaults this meets only the Axivity's short sessions: the E4 and
EmbracePlus commands leave out sessions shorter than 6 hours before any processing
(`--min-session-hours`), so they meet it only when that option is below 1 hour.

Whatever the method, a session too short to fill one epoch is set aside in the same way, before
any step runs: its samples, counted at their own rate, cover less than an epoch, and no row could
be made from it, since the regular clock needs two samples and each method judges wear over a
longer window. This is a floor on what can be processed at all, not a judgement of how much
recording is enough.

A second method is available, DETACH (Vert et al. 2022, `--wear-method detach`), which also uses
the rate of change of temperature. It is not the default, because its temperature thresholds were
set on one device's skin-adjacent sensor, and whether they suit another device is a judgement for
each study. It judges wear over windows of five minutes, so under it a session shorter than five
minutes is set aside, as one shorter than the hour is under the default.

A session in which no worn time is found, a device left in a drawer say, is kept under either
method: its rows are written with `wear_flag` False on every one. With DETACH that verdict deserves
a check, so the command names the session in a warning. DETACH ends a period of non-wear only when
the temperature rises, or stays above 26 °C; a session that begins with the device lying still, in
a cool place, can therefore read as never worn although it moved for days afterwards.

**Why wear is judged from movement.** Other signals say something about wear too: the pulse signal
is lost off the skin, skin conductance falls to almost nothing when the electrodes lose contact,
and skin temperature drifts to the room's. Manufacturers use such signals: consumer watches detect
whether they are worn with their own optical or other sensors, by algorithms they do not publish.
We know of no open, validated method that detects non-wear from the pulse signal, and the published
rules that use skin conductance and temperature were each developed by one group, on one device,
with limited validation. The movement rule is the one the field's open tools share (GGIR and
scikit-digital-health each implement a version of it), it works on every device with an
accelerometer, and so it gives `wear_flag` one meaning across devices. Temperature helps where its
thresholds suit the device, which is what DETACH offers. Skin conductance has its own check of
skin contact, which judges whether the conductance can be trusted rather than whether the device
was worn; the [skin conductance page](skin-conductance.md) describes it.

**Gaps.** After non-wear is found, the gaps in the recording are filled. A gap is any break of more
than one and a half sampling intervals between two samples, a device that stopped recording for a
while within a session. The method that finds sleep counts in samples and needs an unbroken signal,
so each gap is filled with samples of a device lying still (0, 0 and 1 *g* on its three axes) and
marked not worn (`skdh.preprocessing.FillGaps`, with its own defaults). The filled samples are not
measurements: they are left out of the movement measures below, so a gap reads as missing movement,
never as a person lying still.

## Movement in each epoch

Each epoch gets two measures of movement, computed by scikit-digital-health on the calibrated
signal. **ENMO**, the *Euclidean norm minus one* (van Hees et al. 2013), is the length of each
acceleration sample (the square root of x² + y² + z²) minus 1 *g*, with negative values set to
zero, averaged over the epoch. **MAD**, the *mean amplitude deviation* (Vähä-Ypyä et al. 2015), is
the average distance of each sample's length from the epoch's mean length. Both are in *g*.

An epoch is worn only if every one of its samples was worn, and ENMO and MAD are computed whether
or not it was, from the samples the device recorded. The samples written to fill a gap are left
out: an epoch filled throughout has no ENMO or MAD, and an epoch the gap covers in part has them
from its recorded samples, as the first and the last epoch of a recording have them from the
samples they hold. The epoch's `temp_avg` is the mean of its temperature samples within the
device's plausible range (25 to 40 °C for an Empatica's skin sensor, 10 to 45 °C for an
Axivity's), reported when at least half of them are (the
[temperature page](temperature.md) describes it); it is not masked by wear, so a value from an
epoch the device was off reads the room, not the body. Epochs are aligned to the clock, and may
be 1, 5, 10, 15, 30 or 60 seconds long (`--epoch-length-s`, 60 by default). RISE UP's function is
[`riseup.preprocessing.sensors.accelerometer.epoch_raw_signal`](../../reference/api/accelerometer.epoch_raw_signal.md).

## Each night's sleep period

To score sleep, RISE UP first finds the night's *sleep period*: the long stretch in which the
person was lying down to sleep. It uses HDCZA (van Hees et al. 2018), as scikit-digital-health
implements it (`skdh.sleep.Sleep`). In each noon-to-noon window (`--day-window-base 12`), HDCZA
follows the angle of the arm, averaged over five seconds, and how much it changes from one
five-second average to the next, smoothed over five minutes. Where that change stays below a
threshold set from the person's own day (15 times its 10th percentile, kept between 0.1 and 1
degree) for at least 30 minutes, the person is at rest; rest periods separated by less than an
hour are joined, and the longest becomes the night's sleep period. A window shorter than 6 hours
gives no night.

RISE UP keeps scikit-digital-health's settings, and departs from the library's behaviour in three
ways. The library's own internal non-wear checks are switched off, because the non-wear step above
has already decided wear, and one decision of wear is used throughout. Webster's rescoring, in the
next section, is RISE UP's own code. And each 24-hour window is made to end at the sample
where the next one starts, so that no sample falls between two windows. RISE UP's function,
[`riseup.preprocessing.sensors.accelerometer.detect_sleep`](../../reference/api/accelerometer.detect_sleep.md),
runs this step and the next.

HDCZA counts time in samples, so it needs the unbroken signal the gap filling above provides. If
you call `detect_sleep` yourself on times with a gap (two samples more than one and a half
sampling intervals apart), it warns, giving how many gaps there are and the longest in seconds,
because scikit-digital-health would score each gap like the signal around it and the nights a gap
touches cannot be trusted; it still finds the nights. The commands fill the gaps first, so they
never meet this warning.

## Asleep or awake, minute by minute

Within the sleep period, each minute is scored asleep or awake by the Cole–Kripke algorithm (Cole et
al. 1992), as scikit-digital-health implements it. The algorithm was published for activity counts;
scikit-digital-health applies it to its own version of the *activity index* of Bai et al. (2016):
following a 0.25 Hz high-pass filter, the variance across the three axes' values at each sample,
averaged over the minute, and its square root. The library tuned the algorithm's scale factor to
this index, so the two are used together. The scores are then corrected by Webster's rescoring
rules (Webster et al. 1982), which turn short runs of sleep after or between long runs of wake back
to wake. RISE UP applies these rules as published, in the order and with the edge handling of
pyActigraphy, instead of the library's own rescoring.

The result is each epoch's `sleep_stage`: `asleep` or `awake_in_spt` (awake within the sleep
period) inside the night's sleep period, `wake` outside it, and missing where the device was not
worn.

## Nights, hours and days

**Nights.** Each night with a sleep period becomes one row of `intervals`
([`riseup.preprocessing.sensors.accelerometer.aggregate_sleep_episodes`](../../reference/api/accelerometer.aggregate_sleep_episodes.md)):
when sleep began
(`sleep_onset`) and ended (`wake_time`), the total sleep time, the wake after sleep onset, the
sleep latency and the sleep efficiency. The efficiency is scikit-digital-health's: the share of
the sleep period spent asleep, not of the time in bed, so it sits close to its maximum. A night is
dated by the noon that starts its window, so a sleep beginning at 00:30 on Tuesday belongs to
Monday's night. It ends at waking: a minute that starts exactly at `wake_time` is not counted in it.

Nights are never dropped; doubtful ones are flagged in `night_qc_flags`. A night is flagged when its
sleep period is shorter than 3 hours or longer than 12 (the defaults of pyActigraphy's filter on the
duration of a sleep bout), or was worn for less than three quarters of its length (a threshold of
RISE UP's own). Two more flags mark a night that the recording cut short, at its start or at its
end. One is for a night whose day, noon to noon, holds fewer than 16 *valid* hours, hours in which
the device was recording and worn. This is GGIR's rule for a night and its default
(`includenightcrit`), with one difference: GGIR also counts as not valid the time in which the
signal reached the sensor's limit, which RISE UP reports in the quality record and leaves in. The
other is for a sleep period that runs up to the first or the last data of the recording, so that how
long the person slept is not known. A device put on at 20:00, or taken off soon after waking, does
not cost its night. The [night checks](../tables/canonical-tables.md#the-night-checks) lists every
flag.

**Hours.** By default the command also writes the epochs averaged to hours (`--aggregate-to
3600`), with [`riseup.preprocessing.aggregate_epochs`](../../reference/api/aggregate_epochs.md).
An hour's ENMO is the mean over its worn minutes, and the hour counts as worn when at least half
its minutes were (`--min-wear-fraction-per-hour 0.5`). MAD is not carried over: it is a
deviation about each minute's own mean, and averaging it would describe the minutes, not the hour.

**Days.** Each complete calendar day becomes one row of `daily`, with its wear time
([`riseup.preprocessing.build_daily_table`](../../reference/api/build_daily_table.md)). A day is
valid when it has at least 16 hours of wear (`--min-valid-hours-per-day`), the default of the
reference implementation GGIR (Migueles et al. 2019), whose documentation gives it as the default
of its `includedaycrit` argument (GGIR configuration parameters, version 3.4-0). Partial days at
the start and end of a session have no row, and a day with no recording between two sessions has a
row with no wear.

## What it writes

| Table | Columns |
|---|---|
| [`epochs`](../tables/canonical-tables.md#the-epochs-table) | `enmo`, `mad`, `temp_avg`, `wear_flag`, `sleep_stage` |
| [`epochs`, hourly](../tables/canonical-tables.md#the-table-at-a-longer-epoch) | `enmo`, `temp_avg`, `wear_flag`, `n_valid_minutes` (worn minutes) |
| [`intervals`](../tables/canonical-tables.md#the-intervals-table) | `sleep_onset`, `wake_time`, `TST`, `WASO`, `sleep_latency`, `sleep_efficiency`, `midpoint`, `night_qc_pass`, `night_qc_flags`, and their epoch-based counterparts |
| [`daily`](../tables/canonical-tables.md#the-daily-table) | `wear_minutes`, `n_valid_hours`, `is_valid_day` |

Each participant also gets a quality record in `wearables/qc/`, one file saying for each session
whether it was calibrated and whether its fit met the target, how much of it was worn, and what
the plausibility check counted.

## For your methods section

Adapt this paragraph, replacing each `{placeholder}` with the value in your dataset's
[build record](../tables/canonical-tables.md#the-build-record) (`wearables/_BUILD.json`, also shown
in the dashboard under *Preprocess*), and keeping each bracketed phrase only where it applies. The
paragraph names the methods and RISE UP's version; the libraries RISE UP builds on are credited by
citing RISE UP, and the build record lists the version of each (scikit-digital-health, NeuroKit2,
NumPy, pandas, SciPy), should a journal ask for them.

| Placeholder | Key in the build record |
|---|---|
| `{device}` | `device`, under `settings` |
| `{sampling rate}` | `accelerometer`, under `device_sampling_rates_hz`: give every rate it lists |
| `{clock rate}` | `accelerometer`, under `sampling_rates_hz`; under `--resample-hz off` (`resample_hz` empty, under `settings`) there is no regular clock: leave out the bracketed phrase that holds it |
| `{version}` | `riseup`, under `software` |
| `{minimum hours}` | `calibration_min_hours`, under `settings`, rounded up to the next multiple of 12 hours, and at least 12 (24 stays 24, 30 becomes 36, 0 becomes 12) |
| `{epoch length}` | `epoch_length_s`, under `settings` |
| `{window start}` | `day_window_base`, under `settings` (12 is noon) |
| `{window hours}` | `day_window_period`, under `settings` |
| `{hours}` | `min_valid_hours_per_day`, under `settings` |

> Raw tri-axial acceleration ({device}, {sampling rate} Hz) was processed with RISE UP {version},
> separately for each device deployment. The signal was [placed on a uniform {clock rate}-Hz clock by
> nearest-sample matching, then] autocalibrated to local gravity (van Hees et al., 2014) using
> still 10-s windows (each axis's standard deviation below 13 m*g*) with a vector magnitude between
> 0.5 and 1.5 *g*, from the first {minimum hours} h of each deployment's data, extended by 12 h at a
> time until a fit lowered the calibration error below 0.01 *g*, or from all of a deployment holding
> less [; no temperature term was fitted, as the temperature channel measured skin temperature].
> Deployments with less than 12 h of data were not calibrated (the implementation's own minimum),
> and a fit was not used if any axis gain differed from 1 by more than 0.2. [Where no fit reached
> 0.01 *g*, the last fit, on all of a deployment's data, was applied if it did not increase the
> calibration error, and the deployment was flagged; deployments whose fit increased the error, or
> for which no fit could be made, were analysed uncalibrated.]
> Non-wear was assessed in 15-min blocks from 60-min
> windows, with short wear periods between non-wear reclassified (van Hees et al., 2013); a window
> was non-wear when at least two axes had a standard deviation below 13 m*g* (da Silva et al.,
> 2014) and a range below 67 m*g* (the implementation's own value). Recording gaps were filled and
> marked as non-wear. ENMO (van Hees et al., 2013) and MAD (Vähä-Ypyä et al., 2015) were
> computed in {epoch length}-s epochs from the recorded samples, gap-filled samples excluded; an
> epoch counted as worn only if all its samples were. The sleep period was identified in
> {window hours}-h windows starting at {window start}:00 with HDCZA (van Hees et al., 2018), and
> minutes within it were scored with the Cole–Kripke algorithm (Cole et al., 1992), applied to the
> implementation's own variant of an activity index (Bai et al., 2016) with a scale factor the
> implementation tuned to that variant, followed by Webster's rescoring rules (Webster et al.,
> 1982). Nights were flagged when the sleep period was shorter than 3 h or longer than 12 h, when
> the device was worn for less than 75% of it, when the {window hours}-h window held fewer than 16 h
> of recorded wear (the default of GGIR; Migueles et al., 2019), or when the sleep period ran up to
> the start or the end of the recording [; flagged nights were excluded]. Days with at least
> {hours} h of wear were considered valid.

`{minimum hours}` is the value scikit-digital-health applied, on every device: the build record
keeps `calibration_min_hours` as it was given, which at the default, 72, is the same. Keep the
bracketed sentences on the last fit where the build record's `calibration_apply_fit_above_target`,
under `settings`, is `true`, as every command records it. Where it is `false`, or the build record
has no such key (tables built by an earlier version of RISE UP), they do not apply: every last fit
that did not reach 0.01 *g* was then dropped, and the deployment analysed uncalibrated.

## References

The methods:

- Bai J et al. (2016) An activity index for raw accelerometry data and its comparison with other
  activity metrics. *PLoS ONE* 11:e0160644.
  [doi:10.1371/journal.pone.0160644](https://doi.org/10.1371/journal.pone.0160644)
- Chan S, Doherty A. *actipy*: Python toolkit to process wearable sensor data. Software, Zenodo.
  [doi:10.5281/zenodo.14514488](https://doi.org/10.5281/zenodo.14514488)
- Cole RJ et al. (1992) Automatic sleep/wake identification from wrist activity. *Sleep*
  15:461–469. [doi:10.1093/sleep/15.5.461](https://doi.org/10.1093/sleep/15.5.461)
- GGIR configuration parameters, version 3.4-0: the documentation of each argument of the R
  package GGIR and its default.
  [wadpac.github.io/GGIR/articles/GGIRParameters.html](https://wadpac.github.io/GGIR/articles/GGIRParameters.html)
- GGIR NEWS, version 3.0-10: the change log of the R package GGIR, whose entry for that version
  changes the default of `minloadcrit`, the hours the calibration reads first, to 168.
  [github.com/wadpac/GGIR/blob/main/NEWS.md](https://github.com/wadpac/GGIR/blob/main/NEWS.md)
- GGIR issue #1101, "Change default for parameter minloadcrit": the reasons given for that change.
  [github.com/wadpac/GGIR/issues/1101](https://github.com/wadpac/GGIR/issues/1101)
- Hammad G et al. (2021) pyActigraphy: open-source python package for actigraphy data
  visualization and analysis. *PLoS Comput Biol* 17:e1009514.
  [doi:10.1371/journal.pcbi.1009514](https://doi.org/10.1371/journal.pcbi.1009514)
- van Hees VT et al. (2013) Separating movement and gravity components in an acceleration signal
  and implications for the assessment of human daily physical activity. *PLoS ONE* 8:e61691.
  [doi:10.1371/journal.pone.0061691](https://doi.org/10.1371/journal.pone.0061691)
- van Hees VT et al. (2014) Autocalibration of accelerometer data for free-living physical
  activity assessment using local gravity and temperature: an evaluation on four continents.
  *J Appl Physiol* 117:738–744.
  [doi:10.1152/japplphysiol.00421.2014](https://doi.org/10.1152/japplphysiol.00421.2014)
- van Hees VT et al. (2018) Estimating sleep parameters using an accelerometer without sleep
  diary. *Sci Rep* 8:12975.
  [doi:10.1038/s41598-018-31266-z](https://doi.org/10.1038/s41598-018-31266-z)
- Migueles JH, Rowlands AV, Huber F, Sabia S, van Hees VT (2019) GGIR: a research
  community–driven open source R package for generating physical activity and sleep outcomes
  from multi-day raw accelerometer data. *J Meas Phys Behav* 2:188–196.
  [doi:10.1123/jmpb.2018-0063](https://doi.org/10.1123/jmpb.2018-0063)
- da Silva IC et al. (2014) Physical activity levels in three Brazilian birth cohorts as assessed
  with raw triaxial wrist accelerometry. *Int J Epidemiol* 43:1959–1968.
  [doi:10.1093/ije/dyu203](https://doi.org/10.1093/ije/dyu203)
- Vähä-Ypyä H et al. (2015) A universal, accurate intensity-based classification of different
  physical activities using raw data of accelerometer. *Clin Physiol Funct Imaging* 35:64–70.
  [doi:10.1111/cpf.12127](https://doi.org/10.1111/cpf.12127)
- Vert A et al. (2022) Detecting accelerometer non-wear periods using change in acceleration
  combined with rate-of-change in temperature. *BMC Med Res Methodol* 22:147.
  [doi:10.1186/s12874-022-01633-6](https://doi.org/10.1186/s12874-022-01633-6)
- Webster JB et al. (1982) An activity-based sleep monitor system for ambulatory use. *Sleep*
  5:389–399. [doi:10.1093/sleep/5.4.389](https://doi.org/10.1093/sleep/5.4.389)

The library that implements them:

- Adamowicz L, Christakis Y, Czech MD, Adamusiak T (2022) SciKit Digital Health: Python package
  for streamlined wearable inertial sensor data processing. *JMIR mHealth uHealth* 10:e36762.
  [doi:10.2196/36762](https://doi.org/10.2196/36762)
