# Skin conductance

Skin conductance, or electrodermal activity (EDA), is how easily a small current passes between
two electrodes on the skin. It rises when the sweat glands are active, and the sweat glands are
controlled by the sympathetic nervous system alone, so skin conductance is read as a measure of
arousal: it responds to stress, effort, emotion and surprise. This page describes how RISE UP
turns a device's skin conductance samples into four columns of the
[`epochs` table](../tables/canonical-tables.md#the-epochs-table), step by step, with the method,
its publication and the library behind each step. It ends with a paragraph you can adapt for a
paper's methods section.

The pipeline runs on the devices that record skin conductance, the [Empatica E4](../devices/e4.md)
and [EmbracePlus](../devices/eplus.md), with the `e4` extra installed (`pip install "riseup[e4]"`,
which brings NeuroKit2). It runs by default, and `--sensors accelerometer` leaves it out.

## Two parts of one signal

A skin conductance recording has two parts that change at different speeds. The **tonic** part,
the skin conductance level, drifts slowly over minutes and hours, with temperature, hydration and
the general level of arousal. The **phasic** part is made of *skin conductance responses* (SCRs):
quick rises of a fraction of a microsiemens (µS), lasting a few seconds, each one a burst of
sweat-gland activity. Most analyses use both: how high the level is, and how often and how strongly
the skin responds.

Wrist skin conductance is also easily disturbed. When the electrodes lose contact the signal falls
to almost nothing; when the band is knocked it jumps; and off the skin it measures the air. So the
pipeline first decides, sample by sample, which of the signal can be trusted, and only then
measures it.

## The steps, in order

```mermaid
flowchart LR
    S["Skin conductance samples<br/>(and skin temperature)"] --> D["Despiking filter"]
    D --> Q["Quality rules<br/>valid or invalid, per sample"]
    Q --> SEG["Valid stretches<br/>of at least 60 s"]
    S --> L["Level: mean of<br/>the valid samples"]
    Q --> L
    SEG --> P["Phasic part<br/>high-pass filter"]
    P --> R["Responses<br/>of at least 0.05 µS"]
    L --> E["epochs"]
    R --> E
```

Each recording session is processed on its own, at the device's own sampling rate (4 Hz on the E4; 1
to 4 Hz on the EmbracePlus, as the device was set), and summarised at the end into the epochs of the
[accelerometer](accelerometer.md), by
[`riseup.preprocessing.sensors.eda.epoch_session`](../../reference/api/eda.epoch_session.md), which
runs the whole chain on one session. The signal is never resampled. By default a hole in the
recording, any gap of more than one and a half sampling intervals, is never bridged: every step that
filters works on each stretch between holes separately (`--eda-max-gap-s` bridges the holes up to
the length it gives). That length cannot be shorter than one sampling interval, 0.25 seconds at
4 Hz and one second at 1 Hz: consecutive samples lie that far apart, so a shorter one would make
every interval a hole. A value too short at any rate the device records at is refused before
anything runs: below 0.25 seconds on the E4, which records at 4 Hz, and below one second on the
EmbracePlus, which records at 1 to 4 Hz. A device's clock can run a little slow, which puts its
samples a hair more than one interval apart, so a gap counts as a hole only when it is more than
0.5 % longer than the length given; a recording whose clock runs more than 0.5 % slow needs a
length longer than one interval.

Each step checks its settings before it processes a sample. A value that no recording could use,
such as a range whose lower bound is above its upper bound or a share outside 0 to 1, is refused
with a message naming the setting and the value, rather than failing inside a filter later or
emptying the columns without a word.

## Which samples can be trusted

RISE UP follows the quality assessment of Kleckner et al. (2018), a published procedure for
ambulatory wrist skin conductance with four rules. The authors publish their own procedure as MATLAB
software, EDAQA, so RISE UP implements the rules itself in Python, from the paper, with its values
as defaults
([`riseup.preprocessing.sensors.eda.kleckner_validity`](../../reference/api/eda.kleckner_validity.md)).

First, a **despiking filter**,
[`riseup.preprocessing.sensors.eda.despike`](../../reference/api/eda.despike.md), smooths the signal
(a low-pass filter at 0.35 Hz spanning 64 seconds, the paper's design, re-derived for the device's
sampling rate), so that a single spike does not break the rules below. A stretch shorter than the
filter, a little over a minute, cannot be filtered and is judged as recorded. The filtered signal is
used only to judge the samples; everything measured afterwards reads the signal as recorded. Then a
sample is invalid when:

| Rule | A sample is invalid when | Why | Option |
|---|---|---|---|
| 1 | skin conductance is outside 0.05–60 µS, or missing | below 0.05 µS the electrodes have lost contact; above 60 µS the circuit is overloaded | `--eda-range-us` |
| 2 | it changes faster than 10 µS per second | a jump that fast is a knock, not the skin | `--eda-max-slew` |
| 3 | [skin temperature](temperature.md) is outside 30–40 °C, or missing | the band is off the skin, or not yet warmed by it | `--eda-temperature-range-c` |
| 4 | it lies within 5 seconds of a sample invalid by rules 1–3 | the signal settles for a few seconds around each artefact | `--eda-dilation-s` |

The paper's rules concern values out of range: that a missing sample, or a sample whose temperature
is missing, is invalid is RISE UP's addition. For a session without temperature, from a device
with no temperature channel or because the session's temperature is missing, rule 3 is skipped and
the participant's
[*quality record*](../tables/canonical-tables.md#the-quality-records) (the file of checks a build
writes for each participant under `wearables/qc/`) says why. At 4 Hz, rule 2 needs a change of more
than 2.5 µS between two neighbouring samples, a quarter of a second apart. The authors present
their rules as a starting point, to be tuned and reported by each study, which is why each is an
option of the commands
[`python -m riseup.run.e4`](../../reference/commands/e4.md) and
[`python -m riseup.run.eplus`](../../reference/commands/eplus.md).

### Skin contact is not wear

The rules decide whether the skin conductance can be trusted, and that is all they decide. They do
not change `wear_flag`, which comes from the accelerometer on every device (the
[accelerometer page](accelerometer.md#non-wear) explains why). The two answer different questions:
a band can sit on a moving wrist with a dry electrode, worn but with no usable skin conductance.
In the demo recording of the [preprocessing page](../preprocessing.md), the participant took the
band off for three hours on Tuesday afternoon; the skin conductance is invalid throughout, and
becomes valid again only about ten minutes after the band is back on, once the skin has warmed it
above 30 °C.

## The level

`eda_scl_mean`, the skin conductance level, is the mean of an epoch's valid samples, as recorded.
It is left empty when fewer than half of the epoch's samples are valid (`--min-eda-coverage`,
0.5), so that a minute is never described by a few seconds of signal.

## The responses

The responses are found in the phasic part, which is separated from the level by NeuroKit2
(Makowski et al. 2021).
[`riseup.preprocessing.sensors.eda.scr_events`](../../reference/api/eda.scr_events.md) runs the
three steps:

1. **Valid stretches.** The signal is cut at every invalid sample and every hole, and each valid
   stretch is processed on its own, so the filter never joins two pieces of signal across an
   artefact and invents a response. A stretch shorter than 60 seconds is skipped
   (`--min-eda-segment-s`), because the filter needs about 20 seconds to settle. The setting can be
   lowered, but a stretch must hold at least 10 samples, the fewest the filter of step 2 can process
   (it pads the stretch with 9 samples at each end): so above 2.25 seconds at 4 Hz, and above 9
   seconds at 1 Hz. A value too short at any rate the device records at is refused before anything
   runs: 2.25 seconds or less on the E4, which records at 4 Hz, and 9 seconds or less on the
   EmbracePlus, which records at 1 to 4 Hz.
2. **The phasic part.** A high-pass filter at 0.05 Hz (a second-order Butterworth filter, run
   forwards and backwards; NeuroKit2's `eda_phasic` with `method="highpass"`, the method of
   Biopac's AcqKnowledge) keeps what changes within seconds and removes the slow level. NeuroKit2's
   cleaning step, a 3 Hz low-pass filter that NeuroKit2 itself skips at 6 Hz or below, never runs
   on these devices, which sample at 4 Hz or less.
3. **The responses.** NeuroKit2's peak finder (`eda_peaks`) finds every rise of the phasic part, and
   a rise counts as a response when its amplitude is at least 0.05 µS (`--scr-amplitude-min-us`),
   the minimum amplitude widely used in electrodermal research (Boucsein et al. 2012). RISE UP
   applies this threshold itself, in microsiemens: NeuroKit2's own threshold is a fraction of the
   largest response in the signal it is given, so it would change with the length of the
   recording. No other criterion (rise time, spacing between responses) is applied.

Each response is counted in the epoch in which it peaks. `eda_scr_count` is the number of
responses, and `eda_scr_amplitude_sum` the sum of their amplitudes, in µS.

The commands always use this high-pass filter and this peak finder. Called from Python, `scr_events` and
`epoch_session` also accept NeuroKit2's other ways of separating the phasic part (a running median,
on a signal sampled at 0.5 Hz or faster, or a sparse deconvolution; `cvxeda` only where the package
cvxopt is installed) and its `gamboa2008` peak finder. With the running median a stretch must hold
its four-second window, 16 samples at 4 Hz; the sparse deconvolution can stop with an error inside
NeuroKit2 on a stretch of any length, such as a flat one. They refuse NeuroKit2's three other peak
finders, `kim2004`, `vanhalem2020` and `nabian2018`, each with its reason: NeuroKit2 can stop with
an error inside each of them (`nabian2018`, for one, wherever a response peaks on the first sample
of its window), and in a build such an error makes the participant fail, which leaves the tables
unfinished.

The threshold is not written on the rows. It is in each participant's quality record, and two
datasets built with different thresholds have counts that cannot be compared.

## What it writes

| Column | Unit | Holds | Empty when |
|---|---|---|---|
| `eda_scl_mean` | µS | the mean of the epoch's valid samples | fewer than half the samples are valid, or the epoch held none |
| `eda_valid_fraction` | 0 to 1 | the share of the epoch's samples that are valid | the epoch held no sample (0 when it held samples and none was valid) |
| `eda_scr_count` | count | the responses peaking in the epoch | no valid stretch covered the epoch |
| `eda_scr_amplitude_sum` | µS | the sum of those responses' amplitudes | no valid stretch covered the epoch |

An empty response count means "not measured", and zero means "measured, and no response". In the
hourly table, the level is averaged over the worn minutes, the valid share is averaged over every
minute, and the responses are summed.

A session whose recording holds no skin conductance sample (a missing or empty file on the E4, no
block left on the EmbracePlus) leaves all four columns empty for that session, with a warning. A
participant none of whose sessions holds one is processed the same way, with a warning naming
them: the four columns are empty on every row of theirs, and their movement, temperature and pulse
are kept. The summary at the end of the build lists, under `eda`, the participants without skin
conductance in every session and those without it in some, and the
[build record](../tables/canonical-tables.md#the-build-record) keeps the same lists
(`participants_without_sensors`).

Each participant's quality record (`wearables/qc/`) also holds, for each session, the share of
samples each rule rejected, whether rule 3 ran, the number of valid stretches and responses, and
every setting used; and it names each session that held no skin conductance sample, and why. Its
summary over the participant's sessions gives each rule's share too; rule 3's is over the sessions
it ran in, whose number is `n_sessions_rule_3`.

## For your methods section

Adapt this paragraph, replacing each `{placeholder}` with the value in your dataset's
[build record](../tables/canonical-tables.md#the-build-record) (`wearables/_BUILD.json`):

| Placeholder | Key in the build record |
|---|---|
| `{device}` | `device`, under `settings` |
| `{sampling rate}` | `eda`, under `sampling_rates_hz`: give every rate it lists |
| `{version}` | `riseup`, under `software` |
| `{lowest conductance}` | `eda_range_us`, under `settings`: its first value |
| `{highest conductance}` | `eda_range_us`, under `settings`: its second value |
| `{slew}` | `eda_max_slew`, under `settings` |
| `{lowest temperature}` | `eda_temperature_range_c`, under `settings`: its first value |
| `{highest temperature}` | `eda_temperature_range_c`, under `settings`: its second value |
| `{dilation}` | `eda_dilation_s`, under `settings` |
| `{epoch length}` | `epoch_length_s`, under `settings` |
| `{coverage}` | `min_eda_coverage`, under `settings`, as a percentage |
| `{stretch}` | `min_eda_segment_s`, under `settings` |
| `{amplitude}` | `scr_amplitude_min_us`, under `settings` |

> Electrodermal activity ({device}, {sampling rate} Hz) was processed with RISE UP {version}.
> Sample quality was assessed with the procedure of Kleckner et al. (2018): after a 0.35-Hz
> low-pass despiking filter, samples were invalid if skin conductance was outside
> {lowest conductance}–{highest conductance} µS, if it changed faster than {slew} µS/s, if skin
> temperature was outside {lowest temperature}–{highest temperature} °C, or if they lay within
> {dilation} s of an invalid sample. The skin conductance level was the mean of the valid samples
> in each {epoch length}-s epoch, computed where at least {coverage} % of the samples were valid.
> Within each valid stretch of at least {stretch} s, the phasic component was obtained with a
> 0.05-Hz high-pass filter, and skin conductance responses were defined as phasic peaks with an
> amplitude of at least {amplitude} µS (Boucsein et al., 2012). For each epoch, the number of responses and the sum of their amplitudes
> were computed.

## References

The methods:

- Boucsein W et al. (2012) Publication recommendations for electrodermal measurements.
  *Psychophysiology* 49:1017–1034.
  [doi:10.1111/j.1469-8986.2012.01384.x](https://doi.org/10.1111/j.1469-8986.2012.01384.x)
- Kleckner IR et al. (2018) Simple, transparent, and flexible automated quality assessment
  procedures for ambulatory electrodermal activity data. *IEEE Trans Biomed Eng* 65:1460–1467.
  [doi:10.1109/TBME.2017.2758643](https://doi.org/10.1109/TBME.2017.2758643)

The library that implements them:

- Makowski D et al. (2021) NeuroKit2: a Python toolbox for neurophysiological signal processing.
  *Behav Res Methods* 53:1689–1696.
  [doi:10.3758/s13428-020-01516-y](https://doi.org/10.3758/s13428-020-01516-y)
