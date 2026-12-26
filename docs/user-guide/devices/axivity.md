# Axivity AX3 and AX6

The Axivity AX3 and AX6 are research-grade movement loggers, usually worn on the wrist. They record
raw acceleration many times a second and keep a whole *session*, one deployment of the device on a
participant, in a single file; a session typically lasts about a week. RISE UP reads that file
directly and processes it through the same [accelerometer pipeline](../sensors/accelerometer.md) as
every other device, with one command,
[`python -m riseup.run.axivity`](../../reference/commands/axivity.md). This page says what the
Axivity gives, what you supply, which recordings are processed, and what you get.

## What the Axivity records, and what RISE UP uses

The device writes each session to one binary file with the extension `.cwa`, a format published
by the [Open Movement](https://github.com/openmovementproject/openmovement) project. RISE UP
reads the file itself, from that specification, so no other software is needed to convert it. It
uses two of the signals in the file:

| In the file | Rate | Unit | Feeds |
|---|---|---|---|
| acceleration, three axes | as the device was set, typically 100 Hz | *g*, over ±2, ±4, ±8 or ±16 *g* as set | the [accelerometer pipeline](../sensors/accelerometer.md): movement, wear, sleep |
| temperature of the device | one reading per block of samples | °C | the calibration of the accelerometer; `temp_avg` |
| light; an AX6's gyroscope; a magnetometer | | | not read |

A recording with damaged data blocks is still read: each block that cannot be read is left out and
counted (`read_errors` in the participant's
[*quality record*](../tables/canonical-tables.md#the-quality-records), a small file of checks beside
the tables, in `wearables/qc/`). A file that does not begin with a whole header is not read, and its
participant fails (`not a CWA file`).

### Where the temperature goes

```mermaid
flowchart LR
    F[".cwa file<br/>one per session"] --> A["Acceleration<br/>three axes"]
    F --> T["Temperature<br/>of the device"]
    A --> C["Calibration"]
    T --> C
    C --> P["Non-wear, movement<br/>and sleep"]
    P --> E["Canonical tables"]
    T -->|"temp_avg"| E
```

With the default settings the temperature is used twice. It enters the calibration, the step
that corrects each axis's small errors of offset and scale: given the temperature of the sensor
itself, which is what the Axivity measures, the method (van Hees et al. 2014) also corrects the
drift of the readings as the sensor warms and cools. And, averaged over each *epoch* (a fixed
slice of time, a minute by default), the temperature is written as the column `temp_avg`. The
[accelerometer page](../sensors/accelerometer.md) describes every step, and the
[temperature page](../sensors/temperature.md) how `temp_avg` is computed.

## What you supply

The recordings go under `sourcedata/` in the
[dataset folder](../tables/dataset-folder.md#the-devices-files-sourcedata), one folder per
participant:

```text
my-study/
├── dataset_description.json      declares Acronym and TabularFileFormat
├── participants.tsv              optional for this device
└── sourcedata/
    ├── sub-001/wearable/         one session: a .cwa file and a meta.json
    └── sub-002/
        ├── ses-01/wearable/      several sessions: a .cwa file and a meta.json in each
        └── ses-02/wearable/
```

A participant's folder is named `sub-` followed by anything, and its name is the
`participant_id` in every table. It holds either one `wearable/` folder or one `ses-…` folder
for each session, never both. Each `wearable/` folder holds exactly one `.cwa` file, its
extension in either case (`.cwa` or `.CWA`), and a file named `meta.json`. The device's software does not produce `meta.json`: you write it yourself, one for
each session.

```json
{
  "RecordingTimezone": "Europe/London",
  "ManufacturersModelName": "AX3",
  "accelRange": 8
}
```

`RecordingTimezone` is required: the IANA name of the time zone the device's clock was set in,
which nothing in the `.cwa` file gives. RISE UP keeps it in the quality record; and when the
command also computes features over windows of days (`--with-features`), a window holding a day
on which that zone's clocks changed is marked and fails its quality check.

The other two keys are recommended. `ManufacturersModelName` forms, with the `Acronym` in
`dataset_description.json`, the `source` written on every row, such as `mystudy_AX3`; without
it, or where a participant's sessions name different models, `source` is the acronym alone.
`accelRange` is the range the device was set to, in *g*. Two checks in the quality record use
it, and are recorded as not run without it. The file records its range too, and RISE UP compares
the two: a session whose `accelRange` differs from its file's range refuses its participant, with
a message naming both values, because which of the two is wrong is for the study to find out.

**The participants file is optional for this device**: the folder names say whose each recording
is. One that is present must be valid, and does not choose what is processed; the later steps
that group or label participants need it ([The dataset folder](../tables/dataset-folder.md)).

## Which recordings are processed

Every recording under `sourcedata/` is processed; to leave one out, move its folder out and
build again with `--overwrite`. Before reading any signal, the command checks every
participant's folder and every `meta.json` against the above. Where a check fails, the command
stops, having processed no one, and lists the faults under each requirement, up to ten, with the
rest counted.

**Two sessions of one participant must not overlap in time, nor meet inside one minute**: both
would give a row for the same minute, and RISE UP does not choose between two recordings. Such a
participant is refused before any of their signal is read, with a message naming the two sessions
and their times, and the other participants are built; the folder check names them first, as a
warning. To build them, keep one session, by moving the other's folder out of `sourcedata/`, and
build again with `--overwrite`. For this check the command reads the first and last blocks of each
file of a participant with several sessions, never the samples.

The length of a session matters. Each wear method judges wear over a window, of 60 minutes with
the default and of 5 minutes with `--wear-method detach`, and a shorter session is *set aside*:
left out, named in a warning and in the participant's quality record (`sessions_set_aside`, with
the reason), while the participant's other sessions are processed. With either wear method, a session too short to fill one epoch (a
minute, by default) is set aside in the same way: no row could be made from it. A participant with
no session left is refused, and the tables are completed without them. One with no stretch of at
least 6 hours between one noon and the next
has no night: the sleep detector analyses nothing shorter, and `sleep_stage` is empty. One
holding less than 72 hours of data has its calibration fitted on all of it, and one holding less
than 12 hours is not calibrated (below).

A file that is not a `.cwa` recording takes its participant with it. The other participants are
still processed, and the tables stay unfinished until the failure, printed with its reason, is
dealt with ([the command's page](../../reference/commands/axivity.md#when-a-run-stops)).

At the end of a build the command names any recording with more than 1 % of its samples at the
limit of the range the file records, often the sign of a faulty axis. Above that share Walmsley et
al. (2022) left a participant out of their analysis of UK Biobank's wrist recordings, counting the
clipped readings before or after calibration; RISE UP counts them before calibration. It removes
nothing: leaving such a recording out is the study's decision.

## What you get

The four canonical tables, with the minute table and, by default, an hourly one beside it. The
Axivity fills the columns its two signals allow: movement (`enmo`, `mad`), the device's
temperature (`temp_avg`), wear (`wear_flag`) and sleep (`sleep_stage`) in `epochs`; each night's
sleep in `intervals`; and wear time and valid days in `daily`. The pulse, skin conductance and
step columns stay empty. [The canonical tables](../tables/canonical-tables.md) describes every
column.

Four things about the Axivity are worth knowing when you analyse its data:

- **Calibration reads the first 72 hours.** The calibration step
  ([`riseup.preprocessing.sensors.accelerometer.calibrate`](../../reference/api/accelerometer.calibrate.md))
  fits the first 72 hours of a session's data, as van Hees et al. (2014) do, and all of a session
  holding less, provided it holds at least 12 hours; a session holding less than 12 hours is used
  as recorded, and the command says so (`Less than 12 hours of data`). The command's
  `--calibration-min-hours` changes the 72, and the build record keeps the value given. The
  quality record counts the sessions calibrated (`n_sessions_calibrated`), says whether each
  session's fit met the calibration's target (`calibration_target_met`) and gives the hours each session's fit read (`hours_used`, under
  `calibration_fit_report`). Check which sessions were calibrated, by a fit that met the target or
  not, and on how many hours, before comparing the movement of week-long and shorter sessions.
- **The temperature is the device's, not the skin's.** Do not compare `temp_avg` on an Axivity
  with an Empatica band's.
- **Times are the device's clock.** RISE UP keeps the file's times without converting the zone.
  The device's clock knows no time zone, so it does not follow a change of the clocks, and
  RISE UP makes no adjustment for one: in a session that runs across a change, the times after
  it are an hour off the local time.
- **Each session stands alone.** It is calibrated, checked for wear and scored for sleep on its
  own, at its own sampling rate. With session folders, rows carry the folder's name as
  `session_id`; with a single `wearable/` folder, `session_id` is empty.

As for every device, the tables give the same format, not the same scale
([what the canonical tables do not do](../preprocessing.md#what-the-canonical-tables-do-not-do)):
the `source` column, which names the study and the model, keeps the devices apart.

## Running it

```bash
pip install riseup
python -m riseup.run.axivity --data-root my-study
```

The Axivity needs no extra: the accelerometer pipeline is part of the core package. Each
participant's recordings are read whole into memory. This page gives no timing and no build from
start to finish, because the demo datasets hold no Axivity recording; the
[E4 command's example](../../reference/commands/e4.md#an-example) shows such a build.

In the dashboard, the *Preprocess* tab starts the same build
([the dashboard guide](../dashboard.md)). In a notebook or a script,
[`riseup.run.axivity.build("my-study")`](../../reference/api/axivity.build.md) runs it from
Python. Every option of the command, with its default, is on the
[`python -m riseup.run.axivity` page](../../reference/commands/axivity.md).

## References

- van Hees VT et al. (2014) Autocalibration of accelerometer data for free-living physical
  activity assessment using local gravity and temperature: an evaluation on four continents.
  *J Appl Physiol* 117:738–744.
  [doi:10.1152/japplphysiol.00421.2014](https://doi.org/10.1152/japplphysiol.00421.2014)
- Walmsley R et al. (2022) Reallocation of time between device-measured movement behaviours and
  risk of incident cardiovascular disease. *Br J Sports Med* 56:1008–1017.
  [doi:10.1136/bjsports-2021-104050](https://doi.org/10.1136/bjsports-2021-104050)
