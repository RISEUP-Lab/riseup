# Pulse

A wristband's pulse sensor shines light into the skin and measures how much comes back
(photoplethysmography, PPG). Its signal, the *blood volume pulse* (BVP), rises and falls with the
wave of blood that each heartbeat sends under the skin of the wrist. This page describes how RISE UP
turns it into the pulse rate of each epoch and a rating of the signal's quality, in the
[`epochs` table](../tables/canonical-tables.md#the-epochs-table), and into each night's pulse-rate
variability, in the [`intervals` table](../tables/canonical-tables.md#the-intervals-table). (An
*epoch* is a fixed slice of time, a minute by default, summarised by one row.)

The pipeline runs on the devices that record the pulse wave, the [Empatica E4](../devices/e4.md) and
the [Empatica EmbracePlus](../devices/eplus.md), both at 64 Hz, with the `e4` extra installed
(`pip install "riseup[e4]"`, which brings NeuroKit2). It runs by default, and
`--sensors accelerometer` leaves it out. On a [consumer device](../devices/consumer.md), `hr_avg` is
the manufacturer's heart rate, and the other columns of this page are empty.

## Pulse rate, not heart rate

Heart rate is measured from the heart's electrical activity, with an electrocardiogram (ECG),
whose sharp R wave times each beat to within milliseconds. A wrist sensor sees the beat a fraction
of a second later, as a rounder peak.

In a regular rhythm every heartbeat sends one pulse wave, so the *rate* is the same counted either
way. RISE UP writes it in `hr_avg`, and this page calls it the pulse rate; the `source` column
says which device a value came from.

The *variability* is made of differences of a few tens of milliseconds between one *beat interval*
(the time from one beat to the next) and the following one. Measured from the pulse wave it is
**pulse-rate variability** (PRV), not heart-rate variability (HRV). A review of the studies
comparing the two (Schäfer and Vagedes 2013) found the pulse accurate enough when a person is at
rest, though tending to overestimate short-term variability somewhat, and the agreement to worsen
with physical activity and some mental stress, often to an unacceptable extent. RISE UP therefore
names its columns `prv_`, never `hrv_`.

## The steps, in order

```mermaid
flowchart LR
    S["Pulse wave samples"] --> F["Band-pass filter<br/>0.5–8 Hz"]
    F --> B["Beats<br/>one peak per pulse wave"]
    B --> C["Artefact correction"]
    C --> R["Pulse rate<br/>of each beat interval"]
    B --> Q["Quality<br/>each wave against<br/>the average wave"]
    R --> E["epochs<br/>hr_avg, bvp_quality_mean"]
    Q --> E
    B --> V["Night-time variability<br/>finer beat times, correction,<br/>5-minute windows"]
    Q --> V
    N["Sleep periods<br/>from the accelerometer"] --> V
    V --> I["intervals<br/>prv_*"]
```

Each recording *session*, one deployment of the device on a participant, is processed on its own,
at the device's own sampling rate. The beats are found once, and the rate, the quality and the
night-time variability are all measured from them; the rate and the quality are then summarised
into the [accelerometer](accelerometer.md)'s epochs.

Three functions run the steps:
[`riseup.preprocessing.sensors.bvp.detect_beats`](../../reference/api/bvp.detect_beats.md) finds
and corrects the beats and gives the pulse rate at each,
[`riseup.preprocessing.sensors.bvp.summarise_episode`](../../reference/api/bvp.summarise_episode.md)
measures one night's variability, and
[`riseup.preprocessing.sensors.bvp.epoch_session`](../../reference/api/bvp.epoch_session.md) runs
the whole chain for a session. On a piece of a recording they give values a little different from
a build's, because the detector, the quality rating and the correction each read the whole signal
they are given, so process a session whole for values you will analyse.

The settings below are options of [`python -m riseup.run.e4`](../../reference/commands/e4.md) and
[`python -m riseup.run.eplus`](../../reference/commands/eplus.md), recorded in the
[build record](../tables/canonical-tables.md#the-build-record), `wearables/_BUILD.json`; a
function's parameter has no option, and the commands use its default.

## Finding the beats

Everything here is measured from the beats: one *systolic peak*, the top of the pulse wave, for
each heartbeat. The signal drifts and carries noise, and each wave has a second, smaller bump,
which must not be counted as a beat.

RISE UP uses the method of Elgendi et al. (2013), as
[NeuroKit2](https://github.com/neuropsychology/NeuroKit) (Makowski et al. 2021) implements it
(`ppg_clean` and `ppg_peaks`, with `method="elgendi"`). It is the library's default, kept with its
settings: RISE UP did not compare it with the library's other detectors, and the commands have no
option for it. The signal is band-pass filtered between 0.5 and 8 Hz (a second-order Butterworth
filter, run forwards and backwards). Its positive part is squared, and a pulse wave is found where
the average over 0.111 seconds (about a systolic peak) exceeds the average over 0.667 seconds
(about a beat) by a small offset; the wave's most prominent maximum is the beat.

<figure markdown="span">
  ![Ten seconds of a pulse wave: ten waves, each with a tall peak and a smaller second bump, a dot on each tall peak, and one beat interval marked.](../img/pulse.svg)
  <figcaption>Ten seconds of one invented participant's pulse wave, asleep, with the beats RISE UP
  found.</figcaption>
</figure>

In the figure the dots, the beats found, sit on the tall peaks only. The time between two dots is
one beat interval, and 60 divided by it is the pulse rate at that beat: 0.97 seconds gives 62
beats a minute. A beat is a maximum, so the signal must be the right way up: the EmbracePlus
stores its pulse wave upside down, and RISE UP turns it over as it reads the file.

## Correcting artefacts

Movement makes the detector miss a beat here and find a false one there. A missed beat doubles an
interval and halves its rate: a pulse of 70 beats a minute reads as 35, which a slow heart can
have, so no range of plausible rates rejects it. The error has to be recognised from the beats
around it.

The correction is the algorithm of Lipponen and Tarvainen (2019), NeuroKit2's `signal_fixpeaks`
with `method="Kubios"`. It judges each interval against its neighbours, removes the extra beats,
inserts the missed ones, moves the misplaced ones, and repeats while each pass finds fewer
artefacts than the one before.

In NeuroKit2 this correction is off unless asked for (`correct_artifacts=False` in `ppg_peaks`).
RISE UP's commands always apply it to the beats the pulse rate is measured from, with the library's
own settings, written in each participant's
[*quality record*](../tables/canonical-tables.md#the-quality-records) (a JSON file under
`wearables/qc/`).

## Rating the signal's quality

On a moving wrist the pulse wave is often distorted, and a rate measured from it is wrong without
looking wrong. RISE UP therefore rates the signal.

The rating is NeuroKit2's template matching (`ppg_quality` with `method="templatematch"`, the
library's default), which the library describes as loosely based on Orphanidou et al. (2015).
Every pulse wave of the session, before any correction, is compared with the average of all of
them, the *template*. A wave's quality is its correlation with the template: 1 for a wave of
exactly the template's shape, 0 for one unrelated to it, and, rarely, below 0.

**The rating is relative to the recording.** The template is the session's own average wave, so
two sessions' values are not on a common scale: use the rating to rank or filter the minutes
within a recording, not to compare recordings, devices or people. Rule 1 of the night-time
variability, below, nevertheless applies one threshold to every session: the library gives none
for its index, and the value is RISE UP's own choice.

The rating is the slowest step: for a 41-hour demo session, on an Apple M4 Pro, about 40
seconds, against about 7 for finding and correcting the beats and about 3 for two nights'
variability. `--no-bvp-quality` skips it.

The functions accept one other rating, through `epoch_session`'s `quality_method`: the method of
Ho et al. (2025), proposed for the electrocardiogram and applied to the pulse wave by NeuroKit2
(`ho2025`), which rates each beat interval 1 when a second detector finds the same beats and 0 when
it does not. NeuroKit2 offers further methods, and the functions refuse them, each with its reason.
Rule 1 of the night-time variability, below, reads a quality from 0 to 1 with higher better:
`dissimilarity` is 0 at best, for a wave of the template's shape, and `skewness`, `kurtosis` and
`entropy` can read above 1. On two minutes of the sessions demo's pulse, for example, the kurtosis
of the wave reads about 4, so any threshold from 0 to 1 would keep every window. `perfusion` and `relative_power` need the signal before cleaning, which the pulse pipeline
does not give them, and so give no score.

## The pulse rate and the quality of each epoch

Each interval between two successive beats, after correction, gives a pulse rate (60 divided by
the interval in seconds). A rate outside 30 to 200 beats a minute is discarded (`--hr-range-bpm`).
The range is that of the beat intervals the [hrv-analysis](https://aura-healthcare.github.io/hrv-analysis/)
library takes as plausible by default, 300 to 2000 milliseconds (its `remove_outliers`). It catches only gross failures, and leaves a
missed or a false beat to the artefact correction.

`hr_avg` is the mean of the rates of the beats that fall in the epoch, and `bvp_quality_mean` the
mean of the quality of the epoch's samples. Each is empty, never zero, where it was not measured:
`hr_avg` where no rate was kept, `bvp_quality_mean` where no beat was found.

**The two columns are written side by side, and neither censors the other.** `hr_avg` is reported
whatever the quality, and `bvp_quality_mean` says how far to trust it; the threshold is yours to
choose and to report. Neither is masked by `wear_flag` either, because wear is decided by the
accelerometer alone (the [accelerometer page](accelerometer.md#non-wear) explains why). In the
demo recording of the [preprocessing page](../preprocessing.md#an-example-from-start-to-finish),
the band is off for three hours on Tuesday afternoon; the invented signal holds no pulse then, and
`hr_avg`, once the pulse is processed, is empty for those hours. Nothing guarantees that of a real
band on a table.

## Each night's pulse-rate variability

RISE UP measures the variability only during each night's *sleep period*, the long stretch in
which the person was lying down to sleep, found by the
[accelerometer pipeline](accelerometer.md#each-nights-sleep-period). The review cited above found
the pulse accurate enough at rest. Taking the sleep period as that rest follows studies that
measure variability during sleep as a standard resting state (Herzig et al. 2017), which also found
that how reproducible a measure is depends on the stage of sleep. The whole sleep period is used,
minutes scored awake included. The first step below is part of
`detect_beats`; `summarise_episode` runs the others.

1. **Finer beat times.** At 64 Hz one sample lasts 15.6 milliseconds, coarse beside a variability
   of a few tens, so each beat as found is placed at the top of a parabola through its peak sample
   and the two beside it. This refinement is RISE UP's own, and the pulse rate does not use it.
2. **Artefact correction.** The beats of the whole sleep period are corrected at once, by the
   algorithm above, at millisecond resolution; where the recording has a hole, each stretch
   between holes is corrected on its own (see below).
3. **Five-minute windows.** The sleep period is cut into consecutive windows of 300 seconds
   (`--prv-window-length-s`), the standard length for short-term recordings (Task Force 1996).
4. **Gaps.** An interval outside the range of `--hr-range-bpm` (shorter than 0.3 seconds or
   longer than 2, by default) becomes a gap: it is not used, and no difference is taken across it.
5. **Two indices.** In each window that passes the four rules below, NeuroKit2 (`hrv_time`)
   computes RMSSD, the root mean square of the differences between successive intervals, and SDNN,
   the standard deviation of the intervals. The night's row holds the mean and the standard
   deviation of each across its windows.

| Rule | A window is kept when | Why |
|---|---|---|
| 1 | its mean pulse quality is at least 0.9 | a distorted wave gives false beat times, which read as variability |
| 2 | it holds at least 20 beats | fewer are too few to measure variability from |
| 3 | its plausible intervals add up to at least 80 % of its length | a window largely without pulse is not a five-minute measurement |
| 4 | at most 5 % of its intervals are artefacts: beats the correction flagged on its first pass, and gaps | a window needing more repair is not trusted |

Rule 1's threshold is the option `--prv-min-window-quality` (the parameter `min_window_quality`
of `summarise_episode`), a quality from 0 to 1, and `0` switches the rule off; the others are the
parameters `min_beats`, `min_beat_coverage` and `max_artefact_fraction` of `summarise_episode`. Rules 3 and 4 follow published practice: 5 % is the acceptance threshold for
corrected beats that the guide to the Kubios HRV software recommends and sets by default (Tarvainen
et al. 2021), from the authors of the correction algorithm, and was used in five-minute windows by
Schiweck et al. (2022); 80 % coverage of a five-minute window was used for a wrist pulse sensor by
Rinne et al. (2023). Rules 1 and 2, and their values, are RISE UP's own choices, not a published
standard. `prv_n_windows_valid` shows how many windows the four rules left each night. The threshold
is in the build record, not on the rows, and datasets built with different thresholds cannot be
compared. A window whose quality was not computed fails rule 1, so `--no-bvp-quality` leaves the
variability empty unless the rule is switched off. `--no-prv` skips the whole step.

**A recording can have holes.** A *hole* is a stretch of time in which the device wrote no
samples. Data can be missing between two of the files an EmbracePlus recording is assembled from;
an E4 session has no hole but the hour its clock skips at the spring change. RISE UP finds the holes
from the times of the samples: wherever two successive samples are more than one and a half
sampling intervals apart. The Task Force (1996) prefers recordings free of missing data for
measuring variability, with interpolation as its alternative, and a hole interrupts the series of
beats: the last beat before it and the first after it are not neighbours, and the time between
them is not a beat interval. So RISE UP does not interpolate across a hole: the pulse rate and the
variability both split the beats at every hole. The time across a hole gives no rate and no
interval, and each stretch between two holes is corrected on its own. Without the split, the
correction would read a hole of a few seconds as a missed beat and fill it with beats that were
never recorded, which would raise the window's variability. A window that holds a hole keeps the
beats of both sides and is judged by the four rules like any other. The hole's time counts towards
none of its coverage, so a hole of a few seconds costs a window little (in five minutes of a demo
recording, a hole of 2 or 3 seconds left RMSSD within half a millisecond of its value without the
hole), and one longer than a fifth of the window, a minute for five-minute windows, fails rule 3.

SDNN here is a five-minute SDNN, not the 24-hour SDNN of much of the clinical literature, and the
two are not interchangeable (Shaffer and Ginsberg 2017). The ratio of low- to high-frequency power
(LF/HF) is not computed: its reading as a balance between the two branches of the autonomic
nervous system is contested (Billman 2013).

## What the functions refuse

A setting that the steps cannot serve would otherwise fail deep inside a library, or worse, give
empty columns without a word. So each of the three functions checks its settings before it reads
the signal, and refuses such a value with an error that names the setting, the value and what is
allowed:

| Setting | Refused when | Why |
|---|---|---|
| `epoch_length_s` | it is 0 or less, or does not divide a day (86,400 seconds) | the epochs are counted from each midnight and the beats from a fixed instant in 1970, and only a length that divides a day puts the two on one grid; the commands' lengths (1, 5, 10, 15, 30 and 60 seconds) all do |
| `hr_range_bpm` (`--hr-range-bpm`) | its lowest rate is 0 or less, or is not below the highest | a lowest rate of 0 would let a beat interval of any length through |
| `fs` | it is not above twice the upper edge of the filter: above 16 Hz with the default 0.5–8 Hz filter | a filter cannot keep a frequency above half the sampling rate; both devices record at 64 Hz |
| `max_gap_s` | it is 0 or less, or, stretched by 0.5 % to allow for a device's clock running slow, still shorter than one sampling interval | every interval between two samples would be a hole |
| `quality_method` | it is not template matching or `ho2025` | rule 1 reads a quality from 0 to 1, higher better |
| `min_window_quality` | it is below 0 or above 1 | it is a threshold on that quality |
| `window_length_s` (`--prv-window-length-s`) | it is not a whole number of seconds above 0 | `prv_window_length_s` records it as a whole number |
| `sleep_windows` | it lacks `night_date`, `tso_start` or `tso_end` | the nights are read by these names |

The signal itself is checked before the work too. A signal of nothing but missing values is
refused, and so is one with an infinite value, which the filter would spread over the whole
signal: a missing reading must be `NaN`, which NeuroKit2 fills with the last value before it (at
the start of the signal, with the first value after it). A
signal shorter than the detector's long window, 0.667 seconds (43 samples at 64 Hz), is refused as
holding too few samples to find a beat in.

## What it writes

In `epochs`, one row per epoch:

| Column | Unit | Holds | Empty when |
|---|---|---|---|
| `hr_avg` | beats per minute | the mean pulse rate of the epoch's beats | no plausible beat interval ended in the epoch |
| `bvp_quality_mean` | correlation, at most 1 | the mean quality of the epoch's samples | no beat was found in the epoch, or the quality was not computed |

In `intervals`, one row per night:

| Column | Unit | Holds | Empty when |
|---|---|---|---|
| `prv_rmssd_mean`, `prv_sdnn_mean` | ms | the mean, across the night's kept windows, of RMSSD and of SDNN | no window was kept |
| `prv_rmssd_sd`, `prv_sdnn_sd` | ms | their standard deviation across the kept windows | fewer than two windows were kept |
| `prv_n_windows_valid` | count | the windows kept | the variability was not computed (0 when it was, and no window was kept) |
| `prv_n_windows_total`, `prv_window_length_s` | count, s | the windows the sleep period was cut into, and their length | the variability was not computed |

The variability is not computed where the pulse was not processed (`--sensors` without `bvp`, or a
missing or empty pulse file), `--no-prv` was given, or the session held no beat. A session whose
recording holds no pulse sample (a missing or empty file on the E4, no block left on the
EmbracePlus) leaves the columns of both tables above empty for that session, with a warning; a
participant none of whose sessions holds one is processed the same way, with a warning naming
them, and their movement, temperature and skin conductance are kept. The summary at the end of the
build lists, under `bvp`, the participants without the pulse in every session and those without it
in some, the [build record](../tables/canonical-tables.md#the-build-record) keeps the same lists
(`participants_without_sensors`), and each participant's quality record names the sessions without
it, and why. In the hourly table, `hr_avg`
is averaged over the hour's worn minutes and `bvp_quality_mean` over all its minutes. The
[canonical tables page](../tables/canonical-tables.md) describes both tables, and each participant's
quality record holds the counts behind these columns and every setting used.

## For your methods section

Adapt this paragraph, replacing each `{placeholder}` with the value in your dataset's
[build record](../tables/canonical-tables.md#the-build-record) (`wearables/_BUILD.json`), and
dropping each bracketed phrase that does not apply: the one on holes if no session had a hole (each
participant's quality record gives the number of holes of each session, `n_breaks`), the one on
quality if the quality rule was switched off (`prv_min_window_quality` is 0):

| Placeholder | Key in the build record |
|---|---|
| `{device}` | `device`, under `settings` |
| `{sampling rate}` | `bvp`, under `sampling_rates_hz`: give every rate it lists |
| `{version}` | `riseup`, under `software` |
| `{lowest rate}` | `hr_range_bpm`, under `settings`: its first value |
| `{highest rate}` | `hr_range_bpm`, under `settings`: its second value |
| `{epoch length}` | `epoch_length_s`, under `settings` |
| `{window length}` | `prv_window_length_s`, under `settings` |
| `{quality threshold}` | `prv_min_window_quality`, under `settings` |

> Blood volume pulse ({device}, {sampling rate} Hz) was processed with RISE UP {version}, session by session.
> The signal was band-pass filtered (0.5–8 Hz, second-order zero-phase Butterworth) and systolic
> peaks were detected with the algorithm of Elgendi et al. (2013). For the pulse rate, beats were
> corrected for missed, extra and misplaced detections (Lipponen and Tarvainen, 2019), rates
> outside {lowest rate}–{highest rate} beats per minute were discarded, and the rest were averaged
> in {epoch length}-s epochs. Signal quality was the correlation of each pulse wave with the
> session's average pulse wave (template matching, after Orphanidou et al., 2015), averaged over
> each epoch. Pulse-rate variability was computed within each night's sleep period, detected from
> the accelerometer, in consecutive {window length}-s windows (Task Force, 1996), from peak times
> refined by parabolic interpolation and corrected with the same algorithm[ separately within each
> stretch of uninterrupted recording, no interval spanning a hole in the data], implausible intervals
> being treated as gaps. A window was analysed if [its mean signal quality was at least {quality
> threshold},] it held at least 20 beats, its plausible intervals covered at least 80 % of its
> length, and at most 5 % of its intervals were artefactual. RMSSD and SDNN were computed in each
> window and averaged over the night's windows.

## References

The methods:

- Aura Healthcare. *hrv-analysis*, a Python package for heart rate variability analysis, version
  1.0.6: documentation of `remove_outliers`.
  [aura-healthcare.github.io/hrv-analysis](https://aura-healthcare.github.io/hrv-analysis/)
- Billman GE (2013) The LF/HF ratio does not accurately measure cardiac sympatho-vagal balance.
  *Front Physiol* 4:26. [doi:10.3389/fphys.2013.00026](https://doi.org/10.3389/fphys.2013.00026)
- Elgendi M et al. (2013) Systolic peak detection in acceleration photoplethysmograms measured
  from emergency responders in tropical conditions. *PLoS ONE* 8:e76585.
  [doi:10.1371/journal.pone.0076585](https://doi.org/10.1371/journal.pone.0076585)
- Herzig D et al. (2017) Reproducibility of heart rate variability is parameter and sleep stage
  dependent. *Front Physiol* 8:1100.
  [doi:10.3389/fphys.2017.01100](https://doi.org/10.3389/fphys.2017.01100)
- Ho SYS et al. (2025) Accurate RR-interval extraction from single-lead, telehealth
  electrocardiogram signals. *medRxiv* preprint.
  [doi:10.1101/2025.03.10.25323655](https://doi.org/10.1101/2025.03.10.25323655)
- Lipponen JA, Tarvainen MP (2019) A robust algorithm for heart rate variability time series
  artefact correction using novel beat classification. *J Med Eng Technol* 43:173–181.
  [doi:10.1080/03091902.2019.1640306](https://doi.org/10.1080/03091902.2019.1640306)
- Orphanidou C et al. (2015) Signal-quality indices for the electrocardiogram and
  photoplethysmogram: derivation and applications to wireless monitoring. *IEEE J Biomed Health
  Inform* 19:832–838. [doi:10.1109/JBHI.2014.2338351](https://doi.org/10.1109/JBHI.2014.2338351)
- Rinne JKA et al. (2023) Evaluation of a wrist-worn photoplethysmography monitor for heart rate
  variability estimation in patients recovering from laparoscopic colon resection. *J Clin Monit
  Comput* 37:45–53. [doi:10.1007/s10877-022-00854-w](https://doi.org/10.1007/s10877-022-00854-w)
- Schäfer A, Vagedes J (2013) How accurate is pulse rate variability as an estimate of heart rate
  variability? A review on studies comparing photoplethysmographic technology with an
  electrocardiogram. *Int J Cardiol* 166:15–29.
  [doi:10.1016/j.ijcard.2012.03.119](https://doi.org/10.1016/j.ijcard.2012.03.119)
- Schiweck C et al. (2022) Exhausted heart rate responses to repeated psychological stress in
  women with major depressive disorder. *Front Psychiatry* 13:869608.
  [doi:10.3389/fpsyt.2022.869608](https://doi.org/10.3389/fpsyt.2022.869608)
- Shaffer F, Ginsberg JP (2017) An overview of heart rate variability metrics and norms. *Front
  Public Health* 5:258. [doi:10.3389/fpubh.2017.00258](https://doi.org/10.3389/fpubh.2017.00258)
- Tarvainen MP, Lipponen JA, Niskanen J-P, Ranta-aho PO (2021) *Kubios HRV Software User's
  Guide*, version 3.5. Kubios Oy.
  [kubios.com/downloads/Kubios_HRV_Users_Guide.pdf](https://www.kubios.com/downloads/Kubios_HRV_Users_Guide.pdf)
- Task Force of the European Society of Cardiology and the North American Society of Pacing and
  Electrophysiology (1996) Heart rate variability: standards of measurement, physiological
  interpretation and clinical use. *Circulation* 93:1043–1065.
  [doi:10.1161/01.CIR.93.5.1043](https://doi.org/10.1161/01.CIR.93.5.1043)

The library that implements them:

- Makowski D et al. (2021) NeuroKit2: a Python toolbox for neurophysiological signal processing.
  *Behav Res Methods* 53:1689–1696.
  [doi:10.3758/s13428-020-01516-y](https://doi.org/10.3758/s13428-020-01516-y)
