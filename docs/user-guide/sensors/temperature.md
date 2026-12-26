# Temperature

Every research-grade device RISE UP reads records a temperature beside its other signals: an
Empatica band records the temperature of the skin under it, an Axivity the temperature of the device
itself. RISE UP keeps it as one column of the
[`epochs` table](../tables/canonical-tables.md#the-epochs-table), `temp_avg`: the mean temperature
of each *epoch*, the fixed slice of time (a minute by default) that one row summarises. Temperature
has no pipeline of its own. It is averaged beside the movement, by the
[accelerometer pipeline](accelerometer.md), and three other steps of preprocessing read it on the
way. This page says what the column means on each device, how it is computed, what it holds when
the device is off the wrist, and what that means for an analysis.

## The skin's temperature, or the device's

Which temperature a device records is a fact of its design, and the two kinds are different
quantities. An Empatica's sensor reads the skin under the band, so its temperature is a
measurement of the wearer. An Axivity's sensor reads the device itself, and RISE UP uses that
temperature to correct the accelerometer's readings (the calibration, further down).

| Device | Its temperature measures | Recorded |
|---|---|---|
| [Empatica E4](../devices/e4.md) | the skin under the band | 4 times a second |
| [Empatica EmbracePlus](../devices/eplus.md) | the skin under the band | 1 to 4 times a second, as the device was set |
| [Axivity AX3 and AX6](../devices/axivity.md) | the device itself | once for each block of its file, of at most 120 samples (1.2 seconds at 100 Hz), in steps of about 0.3 °C |

**Both kinds land in the same column, in °C, and they are not comparable.** In the invented E4
recordings of the `sessions` [demo dataset](../../getting-started.md), the temperature on the
wrist is about 33 to 35 °C, the skin's. On an Axivity the same column holds the device's own
temperature: the quantity the calibration needs, and not a reading of the skin. Compare and pool
`temp_avg` only within one kind of device; the `source` column on the same row, such as
`demo_sessions_E4`, names the device a value came from. The invented
[consumer](../devices/consumer.md) wristband of the `longitudinal` demo dataset records no
temperature, so its `temp_avg` is empty.

## How `temp_avg` is computed

```mermaid
flowchart LR
    S["Temperature readings"] --> C["On the<br/>accelerometer's clock"]
    C --> B["Readings within the<br/>device's plausible range"]
    B --> M["Mean of each epoch,<br/>if half its samples are within"]
    M --> T["temp_avg<br/>in epochs"]
    C -.->|"the device's own"| K["Accelerometer<br/>calibration"]
    C -.->|"if chosen"| N["Temperature-aided<br/>non-wear"]
    S -.->|"the skin's"| Q["Skin conductance:<br/>skin-contact rule"]
```

The solid arrows lead to `temp_avg`; the dotted ones are the three other uses, described further
down. The temperature travels with the acceleration through the accelerometer pipeline, one
*session* (one deployment of a device on a participant) at a time, and is summarised in the step
that also measures movement, by
[`riseup.preprocessing.sensors.accelerometer.epoch_raw_signal`](../../reference/api/accelerometer.epoch_raw_signal.md).
No library is involved: `temp_avg` is a mean, with two safeguards, a plausible range and a share
of the epoch.

**On the accelerometer's clock.** A device takes fewer temperature readings than acceleration
samples (an E4 takes 4 a second against 32), so each acceleration sample is given the reading
nearest to it in time; on an Axivity, every sample of a block carries the block's reading. Nothing
is interpolated, so the column only ever averages readings the device took. Nearest has no limit,
though: on an Empatica, the first and the last reading are repeated to the ends of the session, and
a stretch without readings is filled from the readings on either side of it. Each participant's
[*quality record*](../tables/canonical-tables.md#the-quality-records), a file under `wearables/qc/`,
gives the longest time between two readings of a session (`max_hold_s`), so such a stretch can be
seen.

**Within the plausible range.** Only readings within a range, both ends included, enter the mean,
and the range depends on what the sensor reads:

| Device | Plausible range | Source |
|---|---|---|
| Empatica E4 | 25 to 40 °C | the range of valid values of Böttcher et al. (2022), who assessed the quality of the E4's skin temperature |
| Empatica EmbracePlus | 25 to 40 °C | the same kind of sensor as the E4's; taking the E4's range for it is RISE UP's own choice |
| Axivity AX3 and AX6 | 10 to 45 °C | RISE UP's own choice: wide enough for a worn device and one left in a cold or a warm room, narrow enough that a failing sensor or a wrongly scaled channel falls outside it |

A skin sensor off the wrist reads the room, so on an Empatica `temp_avg` is empty once the band
has cooled below 25 °C, rather than holding the room's temperature; in a room warmer than that, it
keeps a value. A band worn on cold skin can read below 25 °C too, since Böttcher et al. set their
range with ordinary indoor temperatures in mind, and its `temp_avg` is then empty although it is on
the wrist: the quality record's `n_epochs_worn_cold`, described below, includes such epochs. An
Axivity's sensor reads the device, which needs no skin to be plausible.
[scikit-digital-health](https://github.com/pfizer-opensource/scikit-digital-health) (`skdh`), the
library that does most of the accelerometer pipeline's work, defines no range. A missing reading
counts as outside the range, and so does every sample added to fill a gap in the recording.

**At least half of the epoch.** The mean is reported only when at least half of the epoch's
samples are within the range; otherwise `temp_avg` is empty for that epoch. The rule guards the
one case nothing else catches: a worn device whose temperature sensor is failing, where a mean of
the few good readings would pass for a measurement. One half is RISE UP's own choice; it is also
the share of an hour's epochs that the device commands ask, by default, for the hour to count as
worn (`--min-wear-fraction-per-hour`).

Neither value is an option of the device commands: the range follows the device, as in the table
above, and the share is one half. Both are written in the
[build record](../tables/canonical-tables.md#the-build-record) (`temp_avg_range_c` and
`min_temperature_coverage`), with the range of the check for a failing sensor described below
(`raw_signal_temperature_range_c`), and the range again in the quality record, for each session
(`temp_avg_range_c`). From Python,
[`riseup.preprocessing.extract_canonical_tables`](../../reference/api/extract_canonical_tables.md)
chooses the range the same way unless it is given one (`temperature_range_c`), and
`epoch_raw_signal` takes the range as `temperature_range_c`, which must be given with the
temperature (without it the function raises a `ValueError`), and the share as
`min_temperature_coverage`, 0.5 by default. In the hourly table,
which the commands also write by default, an hour's `temp_avg` is the mean of its epochs that
have a value.

## Off the wrist

The `wear_flag` column says whether the device was on the wrist, as the accelerometer pipeline
judges it from movement. `temp_avg` is **not masked by wear**: it is reported for every epoch
with enough plausible readings, worn or not. Off the wrist, an Empatica's sensor reads the room,
not the body: `temp_avg` follows the band as it cools, and is empty once the band reads below
25 °C. An Axivity's `temp_avg` keeps a value off the wrist, the device's own temperature.

<figure markdown="span">
  ![One invented participant's 41-hour E4 recording: movement above, skin temperature below, with the minutes classified as asleep and as not worn shaded.](../img/demo-recording.svg)
  <figcaption>One invented participant's E4 recording, one row per minute: movement above, skin
  temperature below. Blue marks the minutes scored asleep, grey those classified as not
  worn.</figcaption>
</figure>

On the Tuesday afternoon the band was taken off for three hours. The temperature falls from the
skin's towards the room's, and the line breaks where the band reads below 25 °C; it resumes about
an hour after the grey shading ends, when the band is back on the wrist. Here are those hours in
the table, every half hour:

```python
>>> import pandas as pd
>>> from riseup.preprocessing import read_canonical_tables
>>> epochs = read_canonical_tables("riseup-demo-sessions", epoch_length_s=60)["epochs"]
>>> one = epochs[epochs["participant_id"] == "sub-demo-001"].set_index("timestamp")
>>> half_hours = pd.date_range("2025-02-04 13:00", "2025-02-04 17:00", freq="30min")
>>> one.loc[half_hours, ["temp_avg", "wear_flag"]].round(1)
                     temp_avg  wear_flag
2025-02-04 13:00:00      33.0       True
2025-02-04 13:30:00      25.5      False
2025-02-04 14:00:00       NaN      False
2025-02-04 14:30:00       NaN      False
2025-02-04 15:00:00       NaN      False
2025-02-04 15:30:00       NaN       True
2025-02-04 16:00:00       NaN       True
2025-02-04 16:30:00      31.6       True
2025-02-04 17:00:00      32.7       True
```

The band came off at about 13:10. At 13:30 the temperature is still falling and `temp_avg` holds
it although `wear_flag` is false; from 13:35 the band reads below 25 °C, the room's temperature,
and `temp_avg` is empty. At 15:30 and 16:00 `wear_flag` is true again while `temp_avg` is still
empty. The band went back on only at about 16:10, and the movement rule reads the last 45 to 60
minutes of an off period as worn (the [accelerometer page](accelerometer.md#non-wear) explains
why); the temperature shows what the flag missed. Back on the wrist, the temperature took about
ten minutes to rise above 30 °C.

RISE UP does not mask the temperature by wear and leaves the choice to you, for two reasons.
Which epochs to keep is a decision of the analysis, and `wear_flag` is on the same row to make it.
And the temperature of an unworn band is evidence in its own right: a sign of whether the band was
on the skin that does not come from movement.

For an analysis, this means three things:

- **Read `temp_avg` as a temperature on the wrist only where `wear_flag` is true.**
- **On an Empatica, look again at worn epochs far colder than skin.** The quality record counts,
  for each session, the epochs classified as worn while their temperature was below 30 °C
  (`n_epochs_worn_cold`) and those classified as not worn while it was between 30 and 40 °C
  (`n_epochs_nonwear_warm`), the range of the skin-contact rule below. For these counts an
  epoch's temperature is averaged over its readings within 10 to 45 °C, so an epoch off the wrist
  in a cool room is counted although its `temp_avg` is empty. The counts are for you to read:
  nothing changes `wear_flag`.
- **Take most care with the hourly table.** An hour's `temp_avg` averages its worn and unworn
  epochs alike, unlike its movement (`enmo`), which is averaged over the worn epochs only. An
  hour in which the band was partly off reads between the skin's temperature and 25 °C on an
  Empatica, and between the skin's and the room's on an Axivity, which also keeps a value for an
  hour not worn at all. For an hourly skin temperature, average the epochs yourself, over those
  you decide to keep.

## Where else the temperature is used

Three other steps read the temperature: the readings themselves, not `temp_avg`.

- **The accelerometer's calibration**, on the Axivity: the fit that corrects each axis's offset
  and scale (van Hees et al. 2014) also corrects for temperature where the channel measures the
  device itself; on the Empatica devices, whose channel measures the skin, it does not. See
  [Calibration](accelerometer.md#calibration) and
  [`riseup.preprocessing.sensors.accelerometer.calibrate`](../../reference/api/accelerometer.calibrate.md).
- **Temperature-aided non-wear**, only if you choose it (`--wear-method detach`): DETACH (Vert et
  al. 2022), as scikit-digital-health implements it, calls a still stretch not worn only if the
  temperature is below 26 °C, or below 30 °C and falling faster than 0.2 °C per minute, and ends
  it when movement returns and the temperature is above 26 °C or rising faster than 0.1 °C per
  minute. These thresholds are the library's defaults, developed on one device, the GENEActiv,
  and are not adjusted to an Empatica's skin temperature or an Axivity's own, which is why the
  method is not the default. A session without temperature cannot be processed with it, and is
  set aside (see [What it writes](#what-it-writes)). See [Non-wear](accelerometer.md#non-wear).
- **Skin conductance's skin-contact rule**, on the Empatica devices: a skin conductance sample is
  invalid while the skin temperature is outside 30–40 °C (`--eda-temperature-range-c`), the third
  quality rule of Kleckner et al. (2018), and a session with no temperature skips the rule. See
  [Which samples can be trusted](skin-conductance.md#which-samples-can-be-trusted) and
  [`riseup.preprocessing.sensors.eda.kleckner_validity`](../../reference/api/eda.kleckner_validity.md).

The options are those of each device's command, such as
[`python -m riseup.run.e4`](../../reference/commands/e4.md).

## What it writes

| Column | Unit | Holds | Empty when |
|---|---|---|---|
| `temp_avg`, in `epochs` | °C | the mean of the epoch's readings within the plausible range: skin temperature within 25–40 °C on an Empatica, the device's own within 10–45 °C on an Axivity | fewer than half of the epoch's samples are within the range, as on an Empatica off the wrist once it reads below 25 °C; the session has no temperature (see below); the device records none |
| `temp_avg`, in the hourly `epochs` | °C | the mean of the hour's epochs that have a value, worn or not | no epoch of the hour has a value |

A session without temperature is processed without it, with a warning that names the
participant and the session: on an E4, one whose temperature file is missing or holds no readings
(an empty file, or one with its header alone), and on an EmbracePlus, one whose files hold no
temperature readings. Its `temp_avg` is empty, and the participant's other sessions keep theirs.
The skin-contact rule of skin conductance is skipped in that session and still runs in the others.
The folder check of the E4 command lists the sessions with no temperature file, and the
temperature files that hold no readings, before anything is processed.

With `--wear-method detach`, which reads the temperature, a session without temperature is set
aside instead: it is not processed, a warning names it, and the participant's quality record
lists it with the cause (`sessions_set_aside`). The participant's other sessions are processed. A
participant none of whose sessions has a temperature is refused: the command names them in its
output and writes the tables of everyone else.

Beside the two counts above, the quality record says for each session whether the accelerometer
pipeline had a temperature (`has_temperature`; the entry for skin conductance has its own) and
whether the calibration was given it, and holds the range `temp_avg` averaged within
(`temp_avg_range_c`); the share of the session's readings outside 10–45 °C, a check for a failing
sensor that a band off the wrist does not fail, with that range (`frac_temperature_out_of_range`,
`temperature_range_c`); and, for an Axivity, the formula that converted the device's raw reading
to °C. For a session without temperature, `has_temperature` is false, and nine entries are empty
(`null`), not available, never zero: the two ranges and the share above; the two counts, with the
30–40 °C range they use (`skin_temperature_range_c`); and the counts they are taken from, of the
epochs with a temperature (`n_epochs_temperature_checked`) and of those among them classified as
worn and as not worn (`n_epochs_worn`, `n_epochs_nonwear`). The participant's entries
are those of their sessions with a temperature, and `n_sessions_without_temperature` counts the
others. The
[canonical tables page](../tables/canonical-tables.md) describes every column and the files
written beside the tables.

## For your methods section

Adapt this paragraph, replacing each `{placeholder}` with the value in your dataset's
[build record](../tables/canonical-tables.md#the-build-record) (`wearables/_BUILD.json`), keeping
the first bracketed phrase only for an E4 and the second only if it is what your analysis did. For
an Axivity, write "device temperature" in place of "skin temperature". The share of an epoch's
samples, half, is the record's `min_temperature_coverage`, the same on every device. The
temperature's part in the calibration and in the quality of skin conductance is in the paragraphs of
the [accelerometer](accelerometer.md) and [skin conductance](skin-conductance.md) pages.

| Placeholder | Key in the build record |
|---|---|
| `{device}` | `device`, under `settings` |
| `{version}` | `riseup`, under `software` |
| `{lowest temperature}` | `temp_avg_range_c`, under `settings`: its first value |
| `{highest temperature}` | `temp_avg_range_c`, under `settings`: its second value |
| `{epoch length}` | `epoch_length_s`, under `settings` |

> Skin temperature ({device}) was processed with RISE UP {version}. Readings outside {lowest
> temperature}–{highest temperature} °C [, the range of valid values of Böttcher et al. (2022),]
> were discarded, and the remaining readings were averaged, without interpolation, in {epoch
> length}-s epochs; an epoch's mean was kept only if at least half of its samples lay within that
> range. Temperature was kept for all epochs, whether or not the device was worn
> [; analyses of skin temperature used only the epochs classified as worn from the
> accelerometer].

## References

The methods:

- Böttcher S et al. (2022) Data quality evaluation in wearable monitoring. *Sci Rep* 12:21412.
  [doi:10.1038/s41598-022-25949-x](https://doi.org/10.1038/s41598-022-25949-x)
- Kleckner IR et al. (2018) Simple, transparent, and flexible automated quality assessment
  procedures for ambulatory electrodermal activity data. *IEEE Trans Biomed Eng* 65:1460–1467.
  [doi:10.1109/TBME.2017.2758643](https://doi.org/10.1109/TBME.2017.2758643)
- van Hees VT et al. (2014) Autocalibration of accelerometer data for free-living physical
  activity assessment using local gravity and temperature: an evaluation on four continents.
  *J Appl Physiol* 117:738–744.
  [doi:10.1152/japplphysiol.00421.2014](https://doi.org/10.1152/japplphysiol.00421.2014)
- Vert A et al. (2022) Detecting accelerometer non-wear periods using change in acceleration
  combined with rate-of-change in temperature. *BMC Med Res Methodol* 22:147.
  [doi:10.1186/s12874-022-01633-6](https://doi.org/10.1186/s12874-022-01633-6)

The library that implements them:

- Adamowicz L, Christakis Y, Czech MD, Adamusiak T (2022) SciKit Digital Health: Python package
  for streamlined wearable inertial sensor data processing. *JMIR mHealth uHealth* 10:e36762.
  [doi:10.2196/36762](https://doi.org/10.2196/36762) It implements the calibration and DETACH;
  the skin-contact rule is RISE UP's own code.
