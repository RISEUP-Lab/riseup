# Empatica EmbracePlus

The Empatica EmbracePlus is a research-grade wristband that records the same four signals as the
[Empatica E4](e4.md): acceleration, the pulse wave under the skin (blood volume pulse, BVP), skin
conductance (electrodermal activity, EDA) and skin temperature. Its export is organised differently,
though. Instead of one folder per recording, it gives many files, filed by day, and nothing in it
says where one recording ends and the next begins, or which participant made it. RISE UP therefore
processes an EmbracePlus study with two commands.
[`python -m riseup.run.eplus_materialize`](../../reference/commands/eplus_materialize.md) reads
every file once and works out the *sessions* (a session is one deployment of a device on a
participant) and whose they are. [`python -m riseup.run.eplus`](../../reference/commands/eplus.md)
then turns them into the [canonical tables](../tables/canonical-tables.md), through the same sensor
pipelines as every other device.

This page says what the EmbracePlus gives, what you supply, why there are two commands, which
recordings are processed, and what you get.

## What the EmbracePlus records, and what RISE UP uses

The EmbracePlus stores its recordings as Avro files, a compact binary format. Each file holds one
stretch of recording, with every signal in it. A signal comes as a block: its start time (in
UTC), its sampling rate and its samples, with no time column. RISE UP rebuilds the time of every
sample from the start and rate of its own block, so an error in a stated rate cannot build up
beyond one block.

RISE UP reads four of the signals:

| Signal in the file | What it is | Rate | Unit | Feeds |
|---|---|---|---|---|
| `accelerometer` | acceleration, three axes | 32 or 64 Hz | counts, converted to *g* with the scale each file states | the [accelerometer pipeline](../sensors/accelerometer.md): movement, wear, sleep |
| `temperature` | skin temperature | 1, 2, 3 or 4 Hz | °C | `temp_avg`, described on the [temperature page](../sensors/temperature.md); the skin-contact check of skin conductance |
| `eda` | skin conductance | 1, 2, 3 or 4 Hz | µS | the [skin conductance pipeline](../sensors/skin-conductance.md) |
| `bvp` | blood volume pulse | 64 Hz | the device's own unit | the [pulse pipeline](../sensors/pulse.md): pulse rate, its quality, night-time pulse variability |

The table gives several rates because the rate is a setting of the device. The files do not state
the setting: each block gives the rate the device measured for that block, which need not equal
it. For each session and signal, RISE UP takes the median of the blocks' rates and reads it as
the nearest setting in the table, provided it lies within 2 % of it; a session with a signal that
matches no setting is refused. The accelerometer is then aligned to a uniform grid at that
setting. Skin conductance and the pulse wave are not resampled: each is processed at the rate of
its own samples.

Each file also states how far local time was from UTC while it was recorded. RISE UP uses that
offset to put every sample on local time, which is what the canonical tables hold, so the
EmbracePlus needs no time zone from you.

One detail matters if you compare RISE UP's pulse signal with the files. The EmbracePlus stores the
pulse wave the other way up from the E4. The pulse pipeline finds heartbeats as the peaks of the
wave, so RISE UP reverses the sign of the signal before processing it. Each participant's
[*quality record*](../tables/canonical-tables.md#the-quality-records)
(`wearables/qc/<participant>_qc_summary.json`, a file of checks on that participant's recordings)
says that it did (`BvpSign`).

The files hold four more signals, which RISE UP does not use: the gyroscope, the tags (`tags`, a
list of time marks), and two that the device computes itself, the heartbeats it detects
(`systolicPeaks`) and its step counts (`steps`). RISE UP finds the heartbeats itself, from the
pulse wave, as it does for the E4, and it takes no step counts from this device, so the `steps`
column of the tables stays empty. The other folders of the export, `digital_biomarkers/` and
`metadata/`, are ignored.

## What you supply

The files go under `sourcedata/` exactly as Empatica's export lays them out, with nothing renamed
or moved:

```text
my-study/
├── dataset_description.json
├── participants.tsv
└── sourcedata/
    └── <site>/
        └── <study>/
            └── participant_data/
                └── 2024-01-23/                one folder per day
                    └── ZZZ_101-X00001/        a code, then the band's serial number
                        └── raw_data/
                            └── v<n>/          the version of Empatica's file format
                                ├── <site>-<study>-ZZZ_101_<start>.avro
                                └── …
```

In the folder name `ZZZ_101-X00001`, `ZZZ_101` is the *code* the recording was made under, the
identifier Empatica's export files a participant's data by, and `X00001`, after the last hyphen,
is the band's serial number. Each file's name ends with the time the file starts, as a ten-digit
number of seconds (Unix time).

A code is not enough to say whose a recording is, or which recording it is: one code can cover
several separate periods of wear, and can be given to a second person. So for this device the
participants file has one row per *visit* (the study's own word, kept for its rows), each
occasion on which a participant was given a band, with four columns:

| Column | Holds |
|---|---|
| `participant_id` | the participant |
| `session_id` | the code the band recorded under, as in the folder name |
| `device_sn` | the band's serial number, or its last three characters |
| `timestamp` | the date and time of the visit, in local time |

```text
participant_id  session_id  device_sn  timestamp
sub-001         ZZZ_101     X00001     2024-01-23 11:00
sub-001         ZZZ_101     X00001     2024-03-19 10:30
sub-002         ZZZ_102     X00002     2024-01-25 09:30
```

Here the first participant came twice, two months apart, and the same code was used both times.
**The `session_id` column holds the code, not a session**: for this device the sessions are found
from the recordings, as the next section explains. RISE UP tells the bands used under one code
apart by the last three characters of their serial numbers only, so it cannot say whose each
band's sessions are when two bands recorded under a code the participants file lists end in the
same three characters. The folder check that both commands run first then warns, naming the
participants, the code and the bands, and `python -m riseup.run.eplus` refuses each participant
listed under that code, before reading any of their signal, and builds the others. To build them,
remove that code's rows from the participants file (its recordings are then left out), or keep
one band's folders under the code and process the other band's in a dataset folder of its own;
then build the index and the tables again, both with `--overwrite`. No `timezone` column is
needed. What else a participants file may hold, and the other files of a dataset
folder, are described on [The dataset folder](../tables/dataset-folder.md).

## Why there are two commands

To process a recording, RISE UP must know which files make it up and whose it is. With the E4
both are given: one folder is one recording, and the participants file names it. With the
EmbracePlus neither is. The files of one recording are spread over the folders of every day it
lasted, beside those of any other recording made under the same code. And what a file holds (when
each signal starts, at what rate, for how many samples, at which offset from UTC) can only be
learned by opening it. That does not change from one run to the next, so the work is split in
two, and every file is opened for it only once:

```mermaid
flowchart LR
    A["Avro files<br/>sourcedata/"] --> M["eplus_materialize<br/>opens every file once"]
    P["Participants file<br/>one row per visit"] --> M
    M --> I["Segment index<br/>cache/"]
    I --> E["eplus<br/>processes each session"]
    A --> E
    E --> T["Canonical tables<br/>wearables/"]
```

`python -m riseup.run.eplus_materialize` opens every file once and writes what it learned, the
**segment index**, under `cache/` in the dataset folder. It copies no signal: the index says only
where each stretch of signal is, which session it belongs to, and whose that session is.
`python -m riseup.run.eplus` reads the index, opens only the files of the sessions it processes,
and writes the canonical tables. You run the first command once, and again only when files arrive
or the participants file changes. You can run the second as often as you like, with other
settings or for some participants only, without paying for the first again.

### How recordings become sessions

The first command finds the sessions in two steps. Each step has a setting with no default,
because the right value depends on how your study was run.

**Cutting.** The files of one code and one band are put in time order. Where the gap between the
last sample of one file and the first sample of the next is wider than `--gap-hours`, a new
session starts. With `--gap-hours 6`, for example, a break of four hours in the recording stays
inside one session, and a band that stops and records again a week later gives two.

**Matching.** Each session is then given to a participant. RISE UP looks at the visits in the
participants file that have the session's code and its band, and takes the one whose date is
nearest to the days the session covers, provided it is no further than `--join-tolerance-days`
from them. A visit on a day the session covers is at distance zero. With
`--join-tolerance-days 7`, a session that begins three days after a visit is matched to it, and
one that begins a month later is not. One visit may be matched by several sessions, as when a gap
wider than `--gap-hours` cuts the recording that followed it in two.

Every session ends in one of four states, and only the first is processed:

| State, as the commands print it | Meaning | Processed |
|---|---|---|
| `matched` | a visit with the session's code and band is near enough | yes |
| `extra_deployment` | the participants file lists the code, but no visit with that code and band is near enough | no |
| `unknown_code` | the participants file does not list the code | no |
| `ambiguous` | two visits are equally near, and they name different participants | no |

RISE UP never guesses in the last three cases, and never gives an unmatched session a made-up
participant. The sessions in each state are counted, with their size and hours, when the first
command builds the index and every time the second command runs, so you can see what was left out
and correct the participants file.

The index's files keep an older word for a session, *deployment*: `cache/deployments.parquet` and
its `deployment_id` column, the state `extra_deployment` and
`eplus_deployment_reconciliation.json`; the two words mean the same thing. Each session gets a name of its own, made of its code, the last three
characters of the band's serial number and its start in UTC to the minute, such as
`ZZZ_101-001-20240123T1000`. That name is the `session_id` of the canonical tables. Empatica's
file format uses the word session as well, for the single record that each file holds; that is
one file's signal, not a session in RISE UP's sense.

### Checking the two settings

No value is right for every study, but a choice can be checked. Build the index with the values
you think fit, then read `cache/deployments.parquet`, an ordinary Parquet file with one row per
session (`pandas.read_parquet("my-study/cache/deployments.parquet")`). Three of its columns show
what the two settings did:

- `gap_before_h` is the gap, in hours, that separated a session from the one before it under the
  same code and band, and `duration_h` is the session's length: together they show where the
  recordings were cut;
- `reconciliation` is the session's state: count the sessions in each, and look at those that are
  not `matched`;
- `visit_offset_days` is how far the matched visit lies from the session: 0 on a day the session
  covers, negative when the session begins after the visit, positive when it ends before it.

To try other values, run the first command again with them and `--overwrite`.

### What the first command leaves on disk

The index is four files under `cache/`: a table of where every stretch of signal is
(`segments.parquet`), the table of sessions just described (`deployments.parquet`), a comparison
of the recordings with the participants file, in both directions (`reconciliation.json`), and a
record of what the index was built from (`_MANIFEST`). Each is described on the
[`python -m riseup.run.eplus_materialize` page](../../reference/commands/eplus_materialize.md).

The index describes the folder as it was when the index was built. If recordings are added or
removed afterwards (the index compares their number), or the participants file changes in any
way, or the index was built by a version of RISE UP that lays it out differently, the index is
*stale*: `python -m riseup.run.eplus` refuses to use it, and you build it again
with `--overwrite`.

## Which recordings are processed

`python -m riseup.run.eplus` first checks the folder and the index, before it reads any signal.
Only the sessions in the state `matched` go further. Then:

- a session shorter than 6 hours is skipped (`--min-session-hours`), measured from its first
  sample to its last; `0`, the lowest value, keeps every session, and one shorter than the window
  the non-wear method judges wear over (60 minutes by default, 5 under `--wear-method detach`) is
  then set aside while it is processed, as is one too short to fill one epoch, the length of one row of
  `epochs` (`--epoch-length-s`, a minute by default), under either method;
- a participant two of whose sessions overlap in time is refused before any of their signal is
  read, with a message naming the two sessions, because RISE UP holds one recording of a person at
  a time and does not choose between two, and the others are processed; to build them, you keep
  one of the two visits in the participants file, then build the index and the tables again, both
  with `--overwrite`;
- a participant listed under a code whose two bands' serial numbers end in the same three
  characters is refused before any of their signal is read, as described above, and the others
  are processed;
- if the participants file has two visits of one participant under one code on the same day, a
  session matched to that day cannot be traced to one of them, and the run stops before it reads
  any signal; you keep one row per participant, code and day;
- a block shorter than `--min-block-s`, too short for its stated rate to be trusted, is dropped
  and counted, as is a block that states no usable rate. The option has no default, because it
  decides which samples exist. The index gives the length of every block (in
  `cache/segments.parquet`, `n_samples` divided by `sampling_frequency_hz`), which shows what a
  value would drop;
- a session during which the offset from UTC goes back (the clocks changing in autumn, or a flight
  west) is refused, because the hour that repeats cannot be placed in local time without guessing;
  one during which it goes forward has a gap, as the clock did;
- a session with no accelerometer block left, or with a signal whose rate is not within 2 % of
  one of the device's settings, is refused;
- a session whose temperature, skin conductance or pulse has no block left is processed without
  that signal, with a warning; for skin conductance and pulse, the warning says whether no block
  held a sample at a usable rate or those at a usable rate were all shorter than `--min-block-s`.
  A participant none of whose sessions has a skin conductance or pulse block left is processed the
  same way, with a warning naming them and the signal, and that signal's columns are empty on
  every row of theirs.

A refused session is left out, and the participant's other sessions are still processed. A
participant whose every session is refused or set aside, who is refused for their code's bands, or
two of whose sessions overlap, is refused, named in the output and in
`wearables/qc/eplus_deployment_reconciliation.json`, which also keeps the count of sessions in each
state; the other participants are processed and the tables are completed. The refused participants
are kept in the [build record](../tables/canonical-tables.md#the-build-record) too
(`participants_refused`), so a build that was stopped and then resumed still lists those an earlier
run refused.

A participant built without skin conductance or the pulse, in some or all of their sessions, is
not refused, so you learn of it in four places. The summary printed at the end of the build lists,
for each sensor, how many participants lacked it in every session and how many in some, with their
identifiers. The build record keeps the same lists (`participants_without_sensors`), across a
build that was stopped and resumed. Each participant's quality record
(`wearables/qc/<participant_id>_qc_summary.json`) names, for each sensor, the sessions that held
no sample of it and why: `no samples` (no block held a sample at a usable rate) or `no block long
enough` (its blocks at a usable rate were all shorter than `--min-block-s`). And on the
dashboard, the **Preprocess** tab lists those participants under a finished build, and the
**Explore** tab shows each participant's quality record under **Quality checks**.

## What you get

The four canonical tables, with the minute table and, by default, an hourly one beside it. The
EmbracePlus fills the same columns as the E4: movement (`enmo`, `mad`), skin temperature
(`temp_avg`), pulse rate (`hr_avg`) and its quality (`bvp_quality_mean`), the four skin
conductance columns (`eda_*`), wear and sleep in `epochs`; each night's sleep, with its night-time
pulse-rate variability (`prv_*`), in `intervals`; and wear time and valid days in `daily`. Every
column is described on [The canonical tables](../tables/canonical-tables.md).

It also writes a small fifth table, [`sessions`](../tables/canonical-tables.md#the-sessions-table),
beside the others under `wearables/`, which the E4 does not need. Because the sessions were found by
RISE UP and not listed by you, this table says which visit of the participants file each session was
matched to, by the visit's code and its date and time. It is how you join a session's rows to what
your study recorded at that visit.

Five things about the EmbracePlus are worth knowing when you analyse its data:

- **Sessions depend on two settings.** How many sessions a participant has, and whose each one is,
  follow from `--gap-hours` and `--join-tolerance-days`. Both values are kept in `cache/_MANIFEST`
  and in the [build record](../tables/canonical-tables.md#the-build-record) of the tables
  (`wearables/_BUILD.json`), so report them with your results, and read the counts of unmatched
  sessions before trusting a build.
- **Rates can differ between sessions.** Each session is processed at the rates its own band
  recorded at. Each participant's quality record gives the rates of every session, as measured
  (`StreamRatesHz`) and as the setting they were read as (`StreamNominalRatesHz`), so you can
  check that the sessions you compare were recorded alike.
- **Skin temperature.** As on the E4, the temperature is measured at the skin, not inside the
  device, so it is not used to correct the accelerometer's calibration. Only readings from 25 to
  40 °C enter `temp_avg`, the E4's range, which RISE UP takes for the same kind of sensor: when
  the band is off it reads the room, and `temp_avg` is empty once the band has cooled below
  25 °C (the [temperature page](../sensors/temperature.md) says more).
- **A session without temperature.** If one of a participant's sessions has no temperature,
  its `temp_avg` is empty, with a warning, and the participant's other sessions keep theirs. Under
  `--wear-method detach`, which needs the temperature, such a session is set aside instead, and
  named in the participant's quality record; a participant with no session left is refused.
- **Short sessions.** A session holding less than the 72 hours of data the calibration first
  reads has its calibration fitted on all its data, provided it holds at least 12 hours; a session
  holding less than 12 hours is used as recorded, and the quality record counts the sessions that
  were calibrated. Measures of the daily rhythm need at least five valid days in a window, so a study whose sessions last a
  day or two gets none.

## Running it

```bash
pip install "riseup[eplus,e4]"
python -m riseup.run.eplus_materialize --data-root my-study --gap-hours 6 --join-tolerance-days 7
python -m riseup.run.eplus --data-root my-study --min-block-s 60
```

The `eplus` extra installs fastavro, which reads the Avro files, and the `e4` extra installs
NeuroKit2, which the skin conductance and pulse pipelines use; without it, add
`--sensors accelerometer` to the second command. The values 6, 7 and 60 are examples, to be replaced
by your study's own. No timing is given here, because the demo datasets hold no EmbracePlus
recordings; the example on the
[`python -m riseup.run.e4` page](../../reference/commands/e4.md#an-example) shows a build of the
same kind from start to finish, on invented E4 recordings.

In a notebook,
[`riseup.run.eplus_materialize.build`](../../reference/api/eplus_materialize.build.md) and
[`riseup.run.eplus.build`](../../reference/api/eplus.build.md) run the same two commands from
Python: `eplus_materialize.build("my-study", gap_hours=6, join_tolerance_days=7)`, then
`eplus.build("my-study", min_block_s=60)`. From Python both work in one process unless `workers`
says otherwise, so a script needs no `if __name__ == "__main__":` block; with `workers` above 1
it does, as the commands' pages show. Every option of the two commands, with its default, is on the
[`python -m riseup.run.eplus_materialize` page](../../reference/commands/eplus_materialize.md)
and the [`python -m riseup.run.eplus` page](../../reference/commands/eplus.md).
