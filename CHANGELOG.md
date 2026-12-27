# Changelog

Every release of RISE UP and what it changed. Versions follow
[PEP 440](https://peps.python.org/pep-0440/); the format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0a6] - 2026-12-27

What RISE UP does, in one figure, and an install command that works wherever uv finds an older Python
first. How data are processed, and what every analysis computes, are as in 0.1.0a5.

### Added

- **A figure of what RISE UP does, from a study's data to its results**, on the dashboard's Home tab, in
  the README and on the documentation's home page. What is still to come, or under development, is
  dashed.

### Changed

- **Home's "Progress" says what RISE UP does today** in fewer words, online novelty detection included.
- **Study design lists only analyses that exist.** Ranking and normative modelling, listed there as
  "Not built.", are gone from the page.

### Fixed

- **The documented uv commands name Python 3.14**: `uv tool install --python 3.14
  "riseup[dashboard,models]"`. Without `--python 3.14`, uv takes the first Python it finds, and where
  that is an older one (conda's, or the one in Apple's developer tools) it can stop with "No solution
  found". The README of 0.1.0a5 and earlier on PyPI still shows the command without it.
- **The dashboard guide names every foundation model**: Chronos-3 and TimesFM 2.5 were missing.

## [0.1.0a5] - 2026-12-27

This is 0.1.0a3 with the faults below and under 0.1.0a4 put right. Neither was published on PyPI, so
everything listed under both is new to somebody who used 0.1.0a2.

### Fixed

- **Results opens without the `models` extra.** Installed as `riseup[dashboard]`, on a dataset
  holding a recorded experiment, the Results tab showed `No module named 'pydantic'`, in 0.1.0a2 too.
  It now shows every model tried and what the experiment found, and the parts that read the models
  back in detail say how to install `models`. So does any other part of the dashboard that needs it.
- **The footer keeps "CC BY 4.0" on one line.** The copyright, the version and the licence fit beside
  the acknowledgement on a full-width page, and in a narrower window the line breaks between them.

## [0.1.0a4] - 2026-12-26

Not published on PyPI: 0.1.0a5 holds everything below.

### Fixed

- **The dashboard starts without the `models` extra again.** Installed as `riseup[dashboard]`, to
  process recordings and read tables, 0.1.0a3 showed `No module named 'pydantic'` in place of the
  dashboard. Designing and training a study still need `models`, and Study design says how to install
  it.

## [0.1.0a3] - 2026-12-26

Not published on PyPI: 0.1.0a5 holds everything below.

In short, for somebody who used 0.1.0a2:

- **The documentation has a website**, <https://riseup-lab.github.io/riseup/>, and the dashboard
  links to it.
- **Processing is stricter and says more.** Settings are checked before a recording is read, what
  cannot be processed is refused with the reason, and the build record and the quality record hold
  what a reader needs to judge a build.
- **Which nights pass has changed**: a night fails with fewer than 16 valid hours in its day, or
  when its sleep runs up to the start or the end of the recording.
- **Feature sets, label files and splits are safer**: none can be finished with people missing,
  continued under other settings, or left half written by a refusal.
- **Two more foundation models**, Chronos-3 and TimesFM 2.5, and more ways to score and choose
  models.
- **What to do with work you already have**: process a dataset again with `--overwrite` to have its
  values computed by this release. Feature sets, experiments and kept models of 0.1.0a2 can still be
  read, but a feature set cannot be added to, and a kept model is not applied to a feature set
  computed by this release: run its experiment again.

This release changes some values in the canonical tables, and refuses some settings and inputs that
0.1.0a2 accepted; each entry says whether rebuilding changes values. A dataset folder processed with
an earlier release keeps its values until it is processed again with `--overwrite`. A build that an
earlier release left unfinished cannot be resumed with this one, because the build record now holds
settings the earlier release did not record: start it again with `--overwrite`.

### Added

- **The documentation has a website: <https://riseup-lab.github.io/riseup/>.** It has an
  introduction to each step of a study, a page for each device, sensor and table, and a reference
  page for each command and public function. The dashboard now links to it: beside the settings of
  Preprocess, in Study design, in the quality record, and from Home and Contact. To send those links
  to a copy of the site on your own computer, set `RISEUP_DOCS_URL` to the address `properdocs serve`
  prints before starting the dashboard.
- **A feature set says which version of RISE UP computed it.** Its `config.json` holds
  `riseup_version`, the version that started it. It is a record only: no identifier depends on it.
- **`SchemaError`, `ParticipantRefused` and `OverBudget` can be imported from
  `riseup.preprocessing`**, to catch them by name.
- **`riseup.preprocessing.list_feature_sets`** lists the feature sets a dataset folder holds, by the
  names `read_feature_tables` takes.
- **A build resumed by other code says so.** When an interrupted build of the canonical tables is
  resumed by RISE UP run from a copy of its repository at another commit than the one that started
  it, the command (`riseup.run.axivity`, `riseup.run.e4`, `riseup.run.eplus`) prints one warning
  naming the dataset folder and both commits, since the build's fingerprint holds the versions and
  not the commit and the resume is not refused. Rebuild with `--overwrite` if the change between
  them altered how a table is computed. The fingerprint and every stored value are unchanged.
- **The build record keeps every resume.** When an interrupted build of the canonical tables is
  resumed (`riseup.run.axivity`, `riseup.run.e4`, `riseup.run.eplus`), on the same commit or
  another, its record (`wearables/_BUILD.json`) adds one entry to `resumed`: the commit of the
  RISE UP that resumed it (empty when RISE UP is not run from a copy of its repository) and when, in
  UTC (`utc`). `commit` stays the one the build was started with, so the record still says which
  code resumed the build once the warning above has scrolled away. A build never resumed has no
  `resumed` key and its record is as before; the key is not part of the fingerprint, and no
  identifier or stored value changes. A record whose `resumed` is not a list is refused, naming the
  file, rather than overwritten.
- **The dashboard says when a build was resumed.** Under **Settings used**, on the Preprocess tab,
  a build of the canonical tables that was resumed has one more line: how many times, and each
  other commit of RISE UP that resumed it, by its first seven characters, for example *Resumed
  twice; once by another version of the code (`1a2b3c4`)*. The commit is unknown where RISE UP is
  not run from a copy of its repository: where no commit is known at all, as when RISE UP is
  installed as a package, the line gives the count alone (*Resumed twice.*), and beside a known
  commit such a resume is said to be by code whose commit is unknown. Read from the record's
  `resumed` list; nothing stored changes.
- **`riseup.run.apply` prints the scores.** When an application is written, the command prints
  each score with its 95 % interval over people, over the people the application may be scored on
  (on the model's own cohort its experiment's evaluation set only, on another cohort everyone
  labelled), or why nobody is scored, or why the rows could not be scored (the command still
  exits 0: the application is complete). It scores the rows it holds, reading nothing back.
  `riseup.experiments.read_application` returns the same scores, with whom they were computed
  over, from an application's folder; its `scores` table has the same columns and types whether or
  not anyone is scored: `metric` `string`, `on_everyone` `bool`, `greater_is_better` `boolean`
  (missing where the metric has no better direction), `value`, `ci_low` and `ci_high` `float64`, and
  `n_participants` `int64`. Nothing written changes.
- **`riseup.experiments.ExperimentOptions` and `riseup.experiments.SearchPaused`**: the options of
  `riseup.experiments.run` and the exception it raises when a search pauses, importable from the
  package a caller already uses.
- **The build record says more.** The record a device command (`riseup.run.axivity`,
  `riseup.run.e4`, `riseup.run.eplus`) writes in `wearables/_BUILD.json` now holds the device
  (`device`), the temperature settings (`temp_avg_range_c`, `min_temperature_coverage`,
  `raw_signal_temperature_range_c`) and, once the build has finished, each sensor's sampling rate:
  the rate its signal was processed at (`sampling_rates_hz`, the device's own under
  `--resample-hz off`) and, beside it, the rate the device recorded at whatever `--resample-hz`
  says (`device_sampling_rates_hz`; each session's quality record holds it as `device_fs`); an
  EmbracePlus build also holds when its segment index was built (`index_built_at`). The dashboard's Preprocess tab shows them with the build's settings. No value
  in the tables changes.
- **The quality record says more.** Its `raw_signal_qc` section gives the range of temperatures
  `temp_avg` averaged (`temp_avg_range_c`), how many sessions had no temperature
  (`n_sessions_without_temperature`) and which sessions were set aside, with why
  (`sessions_set_aside`); the dashboard's Quality checks show them. No value in the tables changes.
- **Quality checks**: each recording's quality record now holds the calibration's error before and
  after, the hours and still periods the fit used, and counts of stretches where an axis is
  clipped, stuck or flat (GGIR's and UK Biobank's rules among them). They are reported only: no
  value in the tables depends on them, so none changes.
- **Recordings with a likely faulty accelerometer axis are named**: the raw-sensor commands list,
  when a build finishes, the recordings with more than 1 % of samples at the end of the sensor's
  range, RISE UP's threshold for naming them, and the dashboard's Quality checks mark them. Nothing
  is removed: leaving one out is the study's decision. No value changes.
- **`riseup.run.axivity --calibration-min-hours`**: the hours of data, from the start of each
  session, the accelerometer's calibration fits first, 72 by default (the method's and
  scikit-digital-health's, and the value the command always used), recorded in the build record as
  `calibration_min_hours`, as the E4 and EmbracePlus commands' value already was.
- **Every command's `--help` shows each option's default.** No value changes.
- **The build record keeps the participants a build refused.** A device command's build record
  (`wearables/_BUILD.json`) holds `participants_refused`: each participant left out by rule, with
  the reason, in every run of a build that was stopped and resumed, written as each batch of
  participants is (an empty list when none was refused). The E4 and EmbracePlus reconciliation files
  hold the same list once the build has finished, where they held the last run's refusals only; the
  Axivity command, which writes no reconciliation file, keeps its refusals in the record. A folder's record
  holds the key once the folder is built again, or an unfinished build is resumed; no value in the
  tables changes.
- **A build says who it made without skin conductance or the pulse.** The build record holds
  `participants_without_sensors`: for each sensor, the participants none of whose sessions held a
  sample of it (`every_session`) and those some of whose sessions held none (`some_sessions`), kept
  in every run of a build that was stopped and resumed, as `participants_refused` is. The summary
  printed at the end of a build lists them, and the dashboard's Preprocess tab shows them under a
  finished build. Each participant's quality record names, for each sensor, the sessions without
  it and why (`sessions_skipped`: `no file`, `no samples`, or on the EmbracePlus `no block long
  enough`), and whether that was every session (`every_session_skipped`). No value in the tables
  changes.
- **Chronos-3 as a foundation model**, in two sizes: `chronos3_small` (156 million parameters) and
  `chronos3_tiny` (25 million), from Amazon, read as Chronos-2 is, with the poolings `reg` and
  `mean`, up to 32,768 values per measure. No paper describes it yet; its card cites the makers'
  model card. Unlike Chronos-2's, its vectors change with the unit a measure is recorded in. It
  runs on the CPU or an NVIDIA GPU, not on an Apple GPU: `--device auto` takes the CPU there, and
  `--device mps` is refused. Its text steering is never used, and the `foundation` extra installs
  chronos-forecasting without its text extras. The `foundation` extra now needs
  chronos-forecasting 3, which changes no Chronos-2 vector.
- **TimesFM 2.5 as a foundation model** (`timesfm_2p5`, 200 million parameters), from Google
  Research, run through transformers, which the `foundation` extra now declares. It reads one
  measure at a time, up to 16,384 values, with the poolings `last` (its last patch, the only one
  that has read the whole window) and `mean`. It cannot be told about gaps inside a window, so its
  required `gap_fill` setting offers its makers' rule, `linear`: the values before the first one
  recorded left out, later gaps filled with a straight line, the last value held to the end. Before
  the model reads a measure, RISE UP subtracts the measure's first recorded value in the window from
  all its values: the model scales each part of a series by the spread of the values so far, which
  for a measure holding one value from the start (a heart rate recorded once, a constant 63.28)
  could come out as a rounding error rather than zero, so the model would read rounding as signal.
  Such a measure becomes exactly 0 and is read as constant, whatever its value; for a measure that
  varies, the subtraction changes the vector by rounding only, and makes it the more exact.
  `riseup.run.embed`'s plan names the step on a `shift` line, and the Models tab says it, as it says
  how the gaps are filled and that the model rescales each block of values as it reads it, by the
  mean and spread of the values up to it. An embedding set of TimesFM 2.5 computed before this step
  resolves to a new run, which `riseup.run.embed` computes. No paper describes this version; its
  card cites the model card and the first TimesFM's paper.
- **The dashboard's Models tab says how small one fold is.** Under nested cross-validation, step
  ① now says, above *How should each round choose its best model?*, how many people of each group
  one fold of the study's split holds (counted over the people with windows in the study, as the
  experiment's plan counts them) and, once the models are chosen, how many candidate settings each
  round compares. For a study with labels or values it adds one fixed line of advice: averaging over
  the remaining folds is steadier and the usual choice when groups are small, and choosing on a
  single fold is quicker. No answer is marked as recommended, since no published threshold says when
  a fold is too small. Nothing an experiment writes changes.
- **An embedding run's manifest names the libraries that computed it, and where its weights came
  from.** `riseup.run.embed`'s `manifest.json` records, under `packages`, the versions of the
  model's own libraries by their names on PyPI (`chronos-forecasting`, `momentfm`, `mantis-tsfm`,
  `transformers`, `safetensors`, `huggingface-hub`, as the model needs them), so a computed set
  reused under another release of one of them says so; and, under `weights`, where the weights came
  from: `"verified": false` and `"from": "a folder given by hand"` for a copy given with
  `--weights-dir`, whose revision RISE UP cannot check. No embedding's identity or value changes.
- **`majority_vote` with a fixed cut-off.** An experiment may set `level_aggregation.units` to
  `majority_vote` when its `metrics.threshold_policy` is `{"policy": "fixed", "value": ...}`: each
  window whose probability is at or above the cut-off votes for the positive group, and a person
  (or session) is placed in it when at least half their windows do. Every metric then reads the
  cut-off, the AUROC included (on each person's share of windows that voted), and so does the score
  models are chosen by unless it reads windows (`selection.level` `"unit"`). That share is not a
  probability, so `brier` and `log_loss` are refused under a vote and left out of the scores
  `riseup.run.apply` gives a kept vote model, and the Results tab draws no calibration curve; the Results tab and Study design say the vote in words. Any other policy, or
  none, is still refused before anything is trained, now naming the fixed form; so is a vote under
  `apply` (an `apply` experiment also refuses a kept model that decides by a vote: `riseup.run.apply`
  applies it by its own rule), and `riseup.run.explain` refuses permutation importance of a model
  that decides by a vote. Nothing stored or identified moves for an experiment that does not vote;
  a vote experiment's selection scores and search records are keyed by the vote, and a network's
  model-selection round names the vote and its cut-off, so a vote and a mean on one dataset folder
  never share them.

### Changed

- **A night that its recording cut short is judged by two rules**, for the first night of a
  recording as for its last. It fails with fewer than 16 valid hours (recorded, with the device
  worn) between noon and noon, which is GGIR's rule and default (`TOO_FEW_VALID_HOURS`), or when its
  sleep period runs up to the start or the end of the recording (`SLEEP_AT_RECORDING_EDGE`). Before,
  the last night of a session failed whenever the recording stopped before the next noon, even hours
  after waking, and a first night cut short never failed (`TRUNCATED_DAY_WINDOW`, which is no longer
  written). The first rule also fails a night in the middle of a recording when the device was off
  for more than 8 hours of that night's day. `aggregate_sleep_episodes` takes the bound as
  `min_night_valid_hours`, and `detect_sleep` returns one more column, `day_window_start`.
  Rebuilding changes which nights pass.
- **Feature sets computed by an earlier version are read as before, but not added to.** Because of
  the two corrections to the circadian measures (below), the windowing command refuses to resume, or
  to call complete, a set that an earlier version computed: pass `--overwrite` to compute it again.
  A model kept from an experiment on such a set refuses a set computed by this version; run the
  experiment again to keep a new model. An experiment's id says which version of the circadian
  formulas its feature set was computed with, so an experiment run again on a set computed by this
  version gets a new id, and the earlier one's results stay beside it.
- **A feature set asked for with other settings is refused before anything is read.**
  `riseup.run.windowing` compares every setting with those the set was started with, the time zone
  and the study's `DeploymentRegime` included, and exits with 1, naming each one that differs, in a
  dry run too. Before, the command computed a first batch and stopped with a Python error, called a
  finished set "already complete" without saying that its settings differed, or added windows
  computed under another time zone. The commands that process recordings and compute features in one
  go check this before the first participant.
- **A read over the byte limit suggests only commands that work.** The windowing command's message
  lists the parts to run with `--shards`, and suggests nothing where no smaller command would do the
  same work.
- **`write_canonical_tables` refuses a table the folder already holds**, with `FileExistsError`
  naming every one, before it writes anything. It used to keep the table on disk and return its path
  as if it had written it. Pass `overwrite=True` to replace the tables, or leave out the ones to
  keep.
- **The Axivity command takes `--participants`**, as the other devices' commands do. `--subjects`,
  and `subjects=` in `axivity.build`, still work and warn.
- **`read_participants` and `validate_participants_file` call the dataset folder `root`**, as the
  other readers do: a call that passed `data_root=` by name needs `root=`.
- **`list_labellings` warns about a label file whose catalogue entry cannot be read, and lists the
  others.** It used to raise `ValueError`, `KeyError` or `AttributeError`; `read_labelling` now
  raises `ValueError` in each of these cases.
- **`riseup.run.labels` ends with exit code 2**, not 1, when the `coverage` or `sessions` tables are
  over the reading limit.
- **`riseup.run.labels` and `riseup.run.split` look for another run on the folder before they read
  anything**, in a dry run too, and end with exit code 4 if there is one. A script that read 0 or 3
  there will read 4.
- **`--help` is written for the person running the command**, for every command that has a page on
  the documentation site: what it does, in plain words, with examples, and the page's address.
- **Processing a dataset says once, in a note at the end, that `mad` is not carried to the hourly
  table.** It used to warn once for each participant, though the default settings cause it and
  nothing needs doing.
- **A quality record's number changes.** In each participant's quality record (`wearables/qc/`), the
  share of skin conductance samples rejected for skin temperature is now over the sessions that have
  a temperature to check, and `n_sessions_rule_3` says how many those were. It was over every
  session, so it read too low for a participant with some sessions without temperature. No value in
  the tables changes; process the dataset again to have the new number.
- **A dataset folder whose `Acronym` is empty is refused like one that declares none**, wherever the
  study's name is recorded: by an experiment, by `riseup.run.apply` for the folder a model is applied
  to, by `riseup.run.embed`, `riseup.run.explain` and `riseup.run.pretrain`. A model kept earlier on
  such a folder is treated as another study's wherever it is applied: give the folder an `Acronym`
  and run the experiment again.
- **Study design no longer says that wearable data "add nothing" beyond age and sex** when a model
  does no better than they do: it says the model has not shown that they add anything.
- **What was made from an earlier build is refused while a later build is unfinished.** A feature
  set, normalisation statistics or an embedding run made from one build of the canonical tables is
  now refused as soon as another build has started in that folder, before it records itself as
  finished, where it was accepted until then. The refusal names both builds and the way out:
  `riseup.run.windowing` with the set's settings and `--overwrite` for a feature set,
  `riseup.run.pretrain --overwrite` to refit the statistics, `riseup.run.embed` for an embedding run.
  The Preprocess, Explore and Dataset tabs mark such a set as from an earlier build at the same
  moment, and the Study design and Models tabs mark it where feature sets are offered; until now
  they left it unmarked.
- **NeuroKit2 is in the fingerprint of the E4 and EmbracePlus builds only.** NeuroKit2 processes
  skin conductance and the pulse, which only those two devices record, so installing or removing
  the `e4` extra no longer refuses the resume of an Axivity build. An E4 or EmbracePlus build keeps
  its fingerprint; an Axivity build gets a new one, so an Axivity build interrupted before this
  version cannot be resumed by it: rebuild it with `--overwrite`. Finished folders, and every
  stored value, are unchanged.
- **The refusal of a too-short `--eda-max-gap-s` drops "at the declared rate".** The `e4` and
  `eplus` commands now say "must be at least one sampling interval, 1/fs = 1 s at 1 Hz, …": an
  EmbracePlus's files do not state the rate it was set to, which RISE UP infers from them, and the
  end of the message already names the rates the device records skin conductance at. Only the
  words change.
- **`riseup.experiments.run` takes one memory limit.** `memory_limit_bytes` is removed from
  `riseup.experiments.run` and `riseup.experiments.run_rounds`: the options' `memory_limit_gib`,
  in GiB as `--memory-limit-gib`, is now the limit for a neural network's arrays as for a Ward
  clustering's estimate. Pass `options=riseup.experiments.ExperimentOptions(memory_limit_gib=...)`.
  No value or identity changes.
- **The record readers refuse a cloud location given without its filesystem.**
  `riseup.experiments.list_experiments`, `read_experiment`, `list_cluster_comparisons`,
  `read_cluster_comparison`, `recorded_task_nodes`, `task_view` and `experiments_view` raise
  `ValueError` for a `gs://` address with no `filesystem`, where they listed nothing or said the
  record was missing.
- **`riseup.experiments.experiments_view` refuses a task folder that does not exist** with
  `FileNotFoundError`, as `task_view` does, where it returned an empty table.
- **The leaderboard functions type their columns alike.** `riseup.experiments.recorded_task_nodes`
  types `task_node`, `labelling` and `split` as pandas strings, empty as `<NA>` where it held
  `None`, and `n_experiments` as `int64`, as the task view and the experiments view type theirs,
  with no row found as with rows; `riseup.experiments.headline` returns rows typed as the results
  type them when it finds none.
- **`riseup.experiments.apply` raises `riseup.preprocessing.io.budget.OverBudget` for its byte
  budget**, the error `riseup.experiments.run` raises for its own (a `ValueError`, as before), and
  `riseup.run.apply` exits 2 for it while reading the inputs too, as its exit codes say.
- **Leaderboard (b) on the console shows each score's interval.** `riseup.run.experiment` prints
  `ci_low` and `ci_high` in brackets beside each score that has them.
- **The console says the overall choice's performance is estimated by the procedure's row**, and
  the plan and `riseup.run.apply` that a nested cross-validation's kept model's performance is
  estimated by its outer rounds, where they said it *is* the expected performance. A record
  already written keeps its sentence.
- **`riseup.run.apply` says "dataset folder" in what it prints**, where some of its reasons, its
  plan's `labels` and `recruitment` lines and its `--kept-root` help said "root". So do the
  refusals of a kept model that the folder does not hold, of one kept in cloud storage and asked
  for elsewhere, and of a path that is not a round directory, which `riseup.run.explain` prints too;
  and every command that records a run now refuses a folder whose `dataset_description.json`
  declares no `Acronym` with "the dataset folder declares no Acronym", where it said "the root".
- **The plausible pulse rate is 30 to 200 beats per minute** (it was 30 to 220), the range
  hrv-analysis keeps by default, for `hr_avg` and pulse-rate variability alike; `--hr-range-bpm`
  sets another, and the build record holds it (`hr_range_bpm`). Rebuilding changes `hr_avg` and the
  `prv_*` columns wherever a rate above 200 beats per minute was kept.
- **A session holding less than 72 hours of data has its accelerometer's calibration fitted on all
  its data**, provided it holds at least 12 hours, as van Hees et al. (2014) do with a shorter
  recording and as scikit-digital-health's documentation describes; the library's code left such a
  session uncalibrated. A session holding less than 12 hours is used as recorded, as before. The
  fit is accepted or rejected by the same tests as any other. `--calibration-min-hours` now
  defaults to 72 on every device: the E4 and EmbracePlus commands' default was 24, which served only
  to calibrate their shorter sessions, so a default E4 or EmbracePlus build now records
  `calibration_min_hours` as 72.0. Every raw-sensor build records the 12-hour floor
  (`calibration_min_fit_hours`), so an unfinished build begun before this change is rebuilt, not
  resumed. Rebuilding changes the movement columns (`enmo`, `mad`), and can move wear and sleep
  near their thresholds, wherever the fit now reads other hours: on the E4 and the EmbracePlus,
  every session whose fit was accepted on fewer hours than all of a session shorter than 72 hours,
  or on fewer than 72 hours of a longer one, and every session of 12 to 24 hours, now fitted; on
  the Axivity, every session of 12 to 72 hours, now fitted. A fit accepted on fewer hours before
  may now be rejected; the quality record says which. Axivity sessions of 72 hours or more do not
  change.
- **`temp_avg` averages only skin temperatures on the E4 and the EmbracePlus**, from 25 to 40 °C
  (it was 10 to 45 °C), so an epoch off the wrist has no `temp_avg`. The Axivity, whose sensor reads
  the device's own temperature, keeps 10 to 45 °C, and so does every device's check for a faulty
  temperature sensor; `extract_canonical_tables` takes the range from the device in the same way.
  Rebuilding an E4 or EmbracePlus folder changes `temp_avg`; the episodic demo's `temp_avg` changes
  too (empty wherever it was below 25 °C).
- **Temperature is handled one session at a time** on the E4 and the EmbracePlus. A session without
  it (an E4 `TEMP.csv` missing or holding no readings) is processed without it, with a warning, and
  the participant's other sessions keep theirs.
  Before, such a session cost the whole participant its temperature, or, with `TEMP.csv` missing,
  failed the participant. Under `--wear-method detach`, which judges wear from temperature, such a
  session is set aside, and a participant with no session left is refused while the others are
  built. Rebuilding changes the temperature values of a participant some of whose sessions lack
  temperature.
- **A session shorter than the non-wear method's window is set aside**: under the default
  `--wear-method accel_threshold` the window is 60 minutes, and such a session used to fail its
  whole participant; the other sessions are now processed, and a participant with none left is
  refused. `--wear-method detach` needs a session of five minutes or more. No value changes for a
  participant that built before.
- **A session too short to fill one epoch is set aside, on every wear method**, before any session
  is processed: its samples, counted at their own rate, cover less than one epoch (a minute, by
  default), so no row could be made from it. It is named in a warning and in the quality record
  (`sessions_set_aside`, with the reason `this session is too short to fill one epoch`), the
  participant's other sessions are processed, and a participant with none left is refused; one
  whose sessions are set aside for different reasons is refused with each session's. Under
  `--wear-method detach`, and under either method for a session of a single sample, such a session
  used to fail its whole participant; under the default, a session of two samples or more was set
  aside as shorter than the 60-minute window, and its quality record now gives the new reason. No
  value in the tables changes for a participant that built before.
- **A sample with a missing value is dropped from a recording already on an even clock**, as it
  always was from any other: aligning the accelerometer to a uniform sampling grid
  (`--resample-hz`, `nominal` by default) returns a recording whose samples already lie on the
  grid, as every E4 session's do, at its own times, and now drops each of its samples that holds a
  missing value in any channel, as the grid drops a tick whose sample holds one. On an E4, a blank
  field in `ACC.csv` drops its sample, and one in `TEMP.csv` the movement samples that reading was
  held onto. `riseup.preprocessing.sensors.accelerometer.resample_to_uniform` does the same with
  `drop_unmatched=True`, its default, and still returns every sample with `False`. Before, such a
  sample reached calibration, non-wear detection and the epochs with its missing value; now it
  leaves a gap, filled as any gap is, so its epoch reads not worn.
  **Rebuilding changes the values of a recording whose files hold an empty cell**; a recording
  without one is returned exactly as before.
- **`--min-valid-hours-per-day` must be a whole number from 1 to 24** (exit code 2 otherwise): at 0
  a day with no wear counted as valid, and above 24 no day could be. The functions that take
  `min_valid_hours_per_day` refuse the same values and a fraction (`16.0` is accepted), and refuse
  a value that is not a number (text, `None`, `pd.NA`) or is `True` or `False` with a `TypeError`
  naming the setting, where `True` counted as one hour. A setting still accepted gives the same
  values.
- **The device commands check `dataset_description.json` first**, every problem at once, before any
  recording is read: the file must exist and state `TabularFileFormat` and an `Acronym` (unless
  `--source` gives the source), and a `DeploymentRegime` it states must be a known one. Without them
  a build used to fail later, with a Python error or for every participant.
  `riseup.run.eplus_materialize`, which writes no table rows, only warns of a missing `Acronym`. No
  value changes.
- **On the Axivity**, a participant whose sessions overlap, or share a minute, is refused before
  their recordings are read, and the folder check warns of it; such a participant used to fail at
  the end of processing. A `meta.json` whose `accelRange` contradicts the range the recording holds
  refuses its participant, naming both values; such a participant was built before, with the
  declared range recorded, and rebuilding leaves it out. `--subjects` refuses a name that is no
  participant's folder, before anything is read (exit code 1). Nothing changes for the participants
  who are built.
- **On the EmbracePlus**, a participant listed under a code whose two bands' serial numbers end in
  the same three characters is refused and the others are built, and the folder check warns of it,
  since RISE UP tells the bands of a code apart by those three characters only; to build without
  that code, remove its rows from the participants file, then build the segment index
  (`riseup.run.eplus_materialize --overwrite`, with the settings it was built with) and the tables
  again with `--overwrite`. Tables made from a
  segment index that has been built again since are refused as out of date, where they counted as
  complete. `riseup.run.eplus_materialize` ends with exit code 3 when
  its index is already current (it ended with 0), refuses a missing `fastavro` before anything is
  cleared (exit code 2), refuses by name a participant given with `--participants` who has no usable
  recording, refuses `--workers 0`, and, called from Python, runs one process unless `workers=` says
  otherwise; `--status` needs neither `--gap-hours` nor `--join-tolerance-days`.
  `riseup.run.eplus --backfill-sessions` refuses `--min-block-s`, which it does not use, and
  `riseup.run.eplus --limit 0` is refused with exit code 2. `--reconcile-only`
  (E4 and EmbracePlus) leaves the reconciliation file of a dataset folder that holds a finished
  build's tables as the build wrote it and prints the counts only, where it rewrote the file with
  the command's default settings (a build that has not finished: below, under Fixed). No value
  changes.
- **Stopping a command.** Ctrl-C now ends a command with one line, saying what was kept and how to
  continue, and exit code 130, where it ended in a Python traceback; a stop request (the dashboard's
  Stop button, or a termination signal) prints the same line and still ends with 143. A command that
  resumes says that running it again continues where it stopped. Called from Python, the line is
  printed and `KeyboardInterrupt` raised. No value changes.
- **A participant whose processing runs out of memory ends the run** at once with exit code 6, its
  batch left unwritten for the next run, where it used to count as that participant failing while
  the others went on. No value changes.
- **`riseup.run.check_tables` and `riseup.run.coverage` answer with a line**, saying what is wrong,
  never a Python traceback. They read a csv or tsv table strictly: a value that does not read as its
  column's type (text in a number column, a fraction in a whole-number column, a time with a time
  zone, an empty true-or-false cell) is refused, where it used to be converted silently or to fail
  later. A missing key value is reported as missing, where the tables' checks reported the rows as
  out of order, and `intervals` needs every `night_date` filled and at midnight, as `daily` needs its
  `date`. `check_tables` also checks each epoch table's file name against its epoch length, and
  `coverage --apply` the keys of every epoch file it reads. `check_tables` and
  `read_canonical_tables(validate=True)` refuse a parquet table with a missing value in
  `is_valid_day` or `night_qc_pass`, which is otherwise read as `False`. No value changes.
- **Settings are checked before any recording is read.** The raw-sensor commands
  (`riseup.run.axivity`, `riseup.run.e4`, `riseup.run.eplus`) refuse a setting that would fail or
  empty every recording as bad arguments (exit code 2) before they start, naming the option and
  what it accepts; `extract_epochs` and `extract_canonical_tables` raise before they read a file,
  and each public sensor function checks its settings before it reads the signal. A refusal names the
  option and the value as typed, never a Python parameter (`--min-session-hours: must be 0 or
  more, not -1`). Among the settings refused this way: a negative
  `--min-session-hours` (it was taken as 0); an `--eda-max-gap-s` below one sampling interval at
  any rate the device records skin conductance at (below a quarter of a second on the E4, at 4 Hz;
  below one second on the EmbracePlus, whose slowest rate is 1 Hz, where a value from a quarter of
  a second up to one second was accepted and then failed each participant recorded at 1 Hz); and a
  `--min-eda-segment-s` whose stretches would be too short for NeuroKit2's filter at any rate the
  device records skin conductance at (2.25 s or less on the E4; 9 s or less on the EmbracePlus),
  which `scr_events` and `epoch_session` also refuse at a session's own rate, where it failed
  inside SciPy. Each command's page lists what it refuses. No value changes.
- **A gap tolerance allows for a clock running slow.** With a value given to `--eda-max-gap-s`
  (and, in Python, `max_gap_s` to the skin conductance and pulse functions), a gap now counts as a
  hole only when it is more than 0.5 % longer than the value: a device's clock can run a little
  slow, which puts its samples a hair more than one sampling interval apart. One second, one
  interval at 1 Hz, used to fail an EmbracePlus session measured a hair below 1 Hz, and now builds
  it without cutting it at every sample. The commands still refuse a value below one interval at
  the rates the device records skin conductance at, so the allowance is kept for the clock; a
  recording whose clock runs more than 0.5 % slow needs a value longer than one interval. In
  Python, at a rate measured from the samples, a value down to one interval less the allowance is
  accepted. A build at the default tolerance, 1.5 sampling intervals, is unchanged, and the quality
  record still states the tolerance as given. Rebuilding a dataset folder with a tolerance given
  changes values only where a gap is longer than the tolerance by 0.5 % or less, which is now
  bridged.
- **A negative `--prv-min-window-quality` is refused.** It used to switch the pulse windows'
  quality rule off without a word; `0` still does. In Python, `summarise_episode` now reads
  `min_window_quality=0` as off too, as the commands do: before, it kept the rule on, so a window
  with no quality value was rejected. The commands' values do not change.
- **Methods the pulse and skin conductance steps cannot serve are refused by name.** The pulse
  windows' quality rule reads a score from 0 to 1, higher better, so only `templatematch` and
  `ho2025` are accepted as its method. The skin conductance methods that stop inside NeuroKit2 on
  recordings of ordinary length (`nabian2018`, `kim2004`, `vanhalem2020`) are refused, and so are
  the median phasic methods below 0.5 Hz, where their four-second window holds one sample at most,
  and every phasic method, `sparse` included, at 0.1 Hz or below, where no response can be told from
  the level. No value changes.
- **Signals the pulse and skin conductance functions cannot use are refused by name**: `detect_beats`
  refuses an infinite sample and a signal shorter than its detector's window, where it failed inside
  NeuroKit2, and `scr_events` refuses an infinite sample it is told is valid; a missing reading is
  `NaN`. `detect_sleep` warns when the times have a hole: scikit-digital-health counts time in
  samples, so a night a hole touches cannot be trusted. No value changes.
- **`wear_from_coverage` and `aggregate_epochs` refuse a `min_valid_minutes` outside 0 to the
  epoch's length in minutes**: above it every epoch was not worn, below 0 every epoch worn.
  `build_daily_table`, `compute_daily_validity` and `extract_canonical_tables` (with
  `aggregate_to=None` too) likewise refuse a `min_wear_fraction_per_hour` outside 0 to 1: above 1
  no hour counted as valid, and below 0 every hour did. A setting still accepted gives the same
  values.
- **A participant none of whose sessions holds a sample of a signal `--sensors` asks for is built
  without that signal**: its columns are empty on every row of theirs, a warning names the
  participant and the signal, and the quality record says the signal was skipped in each session,
  where the participant failed and left the build unfinished (an E4 participant whose `EDA.csv` or
  `BVP.csv` is empty or missing in every session, say). Rebuilding adds such a participant to the
  tables; no value changes for the participants built before.
- **An E4 session without its `EDA.csv` or `BVP.csv` is processed without that signal**, as one
  whose file holds no samples already was, where its participant failed and left the build
  unfinished: a warning names the participant and the session, the signal's columns are empty for
  that session, and the participant's other sessions keep theirs. Only `ACC.csv` is needed in
  every session. The folder check lists such a file per participant, as missing from every session
  folder the participants file lists or from some, and the warning for a signal some sessions lack
  now names the participant. Rebuilding
  adds such a participant to the tables; no value changes for the participants built before.
- **Messages name the participant and the session once, in RISE UP's words**: the warnings for a
  session without temperature name both and say only that the session has no temperature; a
  refusal no longer repeats the participant; a set-aside session is said to leave the others
  processed only when there are others; a refused resume names the commands (`command:`); the
  out-of-memory advice of the device commands names no option their resume refuses, and the Axivity
  resume refusal names `--subjects`; `check_tables` and `coverage` say what a folder's description
  lacks in the folder check's words, and name no shard for a table held in one file; a dataset
  folder that does not exist is said not to exist. No value changes.
- **Times that carry a time zone are refused** by the accelerometer's resampling, non-wear,
  epoching and sleep-window steps and by `build_daily_table`. RISE UP reads local clock times:
  convert to the recording's local time and drop the zone first, since a silent conversion would
  move samples to another day. No value changes.
- **`build_daily_table` refuses repeated times**, saying how many and the first. No value changes.
- **`write_canonical_tables`** returns only paths that exist, refuses an epoch length the tables
  do not allow, and refuses a table the folder already holds in another format, with or without
  `overwrite`, rather than writing a second copy beside it; that other file is never deleted. No
  value changes.
- **The longitudinal demo**: a night before a person's first recorded day now belongs to their
  first session, not to `ses-00`, which no other table holds. A demo made with an earlier release
  differs in those nights' `session_id` only.
- **The demo datasets: an age for every person, and dropouts who leave at a visit.** A demo of *n*
  people now takes *n* evenly spaced ages from 18 to 70, one per person, so no two people in a demo
  of up to 52 share an age, and a larger demo uses every whole age; the two groups' mean ages stay
  equal. Before, each age was shared by four people, and the sessions demo's eight people were all
  31 or 57. Usual steps per day fall a little with age above 40, so some people's steps move
  slightly, on every demo. On the longitudinal demo, the two early dropouts now leave at their
  second visit, and their record ends on that visit's day. Before, it ran two weeks past that
  visit, into a session that no row of the participants file closed and a label file did not
  cover. A demo made with an earlier release keeps its old values: delete its folder and make it
  again to get the new ones.
- **`read_canonical_tables` refuses an epoch length the folder does not hold.** In a folder of
  minute and hourly epochs, `epoch_length_s=300` now raises `ValueError` naming the lengths the
  folder holds, where it returned `intervals` and `daily` alone and the slip surfaced later as a
  `KeyError`. A table named in `tables` at that length still raises `FileNotFoundError`, and a
  folder with no epochs at all still returns without them. No stored value changes.
- **A column that `participants.json` gives the `Format` `date` is read by the rule of
  `timestamp`.** In a CSV or TSV participants file it is read as text, and a value that is not a
  full ISO 8601 date (`2025`, `2025-02`, `2025/02/18`, `2025.02.18`, `2025-2-8`) is named with its
  row by `check_tables` and refused by a step that uses the column, where pandas' own reading took
  `2025` as the 1st of January. A Parquet file that stores such a column as text is held to the
  same rule; dates a Parquet file stores as dates are read as before, and a column given the
  `Format` `datetime` keeps its own, looser rule, with the change in the next entry. Read as text,
  a column of dates written without hyphens (`20250218`, with or without missing values) and a
  column with no value at all are now accepted, where they were read as numbers and refused. No
  stored value changes.
- **A participants column given the `Format` `datetime` refuses a date that names no day.** This
  is a new refusal for a file you supply: a column 0.1.0a2 read can now be refused. A year alone
  or a year and a month (`2025`, `2025-02`, `2025/2`, `2025.02`, `2025 02`) was read as the 1st of
  January or of the month; it is now named with its row by `check_tables`, as a column
  given the `Format` `date` names it, and a step that uses the column refuses it until the date is
  written in full or left empty. The time of day stays optional, and every full date the column
  read before is still read (`2025-02-18`, `2025-02-18T09:30`, `20250218T0930`, `2025/02/18`, a
  time zone). Any other value the column cannot read is now named with its row too, where the
  message counted the rows and people. A column of years is a number: give it the `Format`
  `integer`. No stored value changes.
- **A split file a study supplies may leave out `pretrain_set`.** Such a file holds everyone it
  lists out of pre-training, which is what a study that pre-trains nothing means:
  `riseup.run.split --from-file` prints a line saying so and freezes the split with the column
  written in, `pretrain_held_out` on every row, and `read_frozen_split` and `freeze_split` read a
  file or frame without it the same way. It is the same split, with the same fingerprint, as a file
  that gives everyone `pretrain_held_out`; a file that has the column is read exactly as before,
  and its fingerprint does not change. Pre-training refuses such a split by name, since nobody is
  left to pre-train on. A file without `participant_id` is still refused, and so is one with the
  column named otherwise (`Pretrain_set`, `pretrain-set`, a stray space), which would otherwise be
  read as leaving it out.
- **On the EmbracePlus, a participant two of whose recordings overlap in time is refused**, the
  message naming the two sessions, and the others are built, where the whole run stopped with exit
  code 1 before reading any signal; a dry run names the participants it would refuse.
  `--backfill-sessions` still stops on such a folder. No value changes for the participants built,
  and a folder the run stopped on can now be built for the others.
- **On the E4**, `--participants` refuses by name a participant with no usable session (not in the
  participants file, no session folder, or every session shorter than `--min-session-hours`) before
  anything is written (exit code 1), where such a name failed as a participant and left the build
  unfinished; `--limit` below 1 is refused when the options are read (exit code 2), where `--limit
  0` wrote a build record and ended with exit code 1 and `--limit -1` left the last participant out
  without a word. Both are answered as `riseup.run.eplus` answers them. No value changes.
- **The pulse's gap tolerance of infinity is accepted before the rate is known**
  (`sensors.bvp.check_settings(max_gap_s=inf)`), as it was once the rate was known and as the skin
  conductance's is; and a skin conductance rate of 0.1 Hz or below, refused for every method that
  separates the responses, is no longer said to be refused for NeuroKit2's high-pass filter where
  the method (`sparse`, `cvxeda`, the median methods) does not use it. No value changes.
- **A dataset folder that does not exist gets one answer from every command that reads one**: each
  prints `error: no such dataset folder: <path>` and stops with exit code 2, before it reads or
  prints anything else. `riseup.run.e4`, `riseup.run.axivity`, `riseup.run.coverage` and
  `riseup.run.check_tables` stopped with exit code 1 after a folder check, a report or a `REFUSED:`
  line; `riseup.run.split`, `riseup.run.labels`, `riseup.run.experiment`, `riseup.run.apply`,
  `riseup.run.compare_clusters`, `riseup.run.leaderboard` and `riseup.run.embed` stopped with a
  message about something the folder lacked, a missing description or a run not found, most with
  exit code 1; `riseup.run.windowing` stopped with a Python error. `riseup.run.labels --from-file`
  no longer writes a label file into a folder that does not exist. A folder on cloud storage is
  answered as before, and `riseup.run.demo` still makes the folder it is given. `riseup.run.windowing`
  also refuses a folder with no `dataset_description.json`, or one declaring no `TabularFileFormat`,
  in the words and with the exit code 2 of `riseup.run.split`, before it prints its settings, where
  it stopped with a Python error. Nothing is written.
- **The device commands' messages are worded one way** (wording only): each event is said in the
  same words by `riseup.run.e4`, `riseup.run.eplus` and `riseup.run.axivity`; a message names the
  option you typed where it named a Python setting (`--wear-method detach`, `--gap-hours 6`), also
  in the reasons a build record keeps; a refusal no longer repeats the participant's name; and
  scikit-digital-health's warning of a division by zero on a session worn throughout, which changes
  no value, is no longer shown. No value changes.
- **The `--help` of `riseup.run.e4` and `riseup.run.axivity` is written for the user**, as
  `riseup.run.eplus`'s is: what the command does, what it reads and writes, examples to copy, and
  each option in plain words; `riseup.run.coverage`'s `--apply` no longer names an internal guard.
  Text only: no option, default or check changes, and nothing a command does or stores changes, so
  a rebuild changes nothing.
- **A tie is a tie up to rounding.** The same exact score can come out as two floats a unit in the
  last place apart, by the order its sums were taken in (an AUROC of 21/36 as both
  0.5833333333333333 and 0.5833333333333334). Two scores within 10⁻¹² of each other, absolutely or
  relative to their size (`riseup.models.schema.SCORE_TIE_TOLERANCE`,
  `riseup.models.schema.scores_tie`), are now one score in three places. A search's tie and the
  overall choice among models (`riseup.models.search.choose`) draw between them with the seed,
  where the higher float used to win. A permutation draw within 10⁻¹² of the real model's score
  counts as reaching it (`riseup.analysis.permutation.permutation_p_value`), where a draw a
  rounding below went uncounted and the p-value came out too small by 1/(B + 1) for each such draw.
  Three novelty p-values are computed by the same function and move alike where a draw ties: the
  diagnostics' shifted-sensitivity p-value and maximum statistic's, and the readings'
  `chance_time_shift_p`. A novelty detector's choice among its alarm settings and the diagnostics'
  replication pick take the same rule, where only exactly equal scores used to tie. **An existing
  record keeps its p-values, and the choices it made, until it is scored again**: run the same
  experiment with `--rescore` to recount its p-values and draw its choice among models again. A
  search's choice of setting is kept on a rerun or a rescore while it is still among the best,
  since rounds were fitted under it; only a run with `--overwrite` draws it anew. Under `nested_cv`
  the final setting is drawn with the seed on every run, and a rescore, which never fits, takes a
  tied setting whose final round is fitted where the draw's is not; a plain rerun may fit the final
  round of the setting the seed now draws, and a rescore after it scores that one. Either changes
  only where two scores tied. The dashboard's tie sentence now says
  "equal up to rounding" for "exactly equal".
- **Three more ties take the same rule.** A tuned threshold's tie between two cut-offs
  (`riseup.analysis.thresholds.tune_threshold`, where the highest cut-off wins) is now two values
  within 10⁻¹² by `riseup.models.schema.scores_tie`, which replaces its own tolerance of 10⁻¹³;
  `riseup.analysis.thresholds.TIE_TOLERANCE` is removed. A model's row in the task view
  (`riseup.analysis.leaderboard.task_view`, `python -m riseup.run.leaderboard`) is the first
  experiment's by id where it scored the same in two, now also where that score was stored as two
  floats a rounding apart. A rung keeping its `top_k` best settings' weights counts the settings
  whose score ties the *k*-th best as tied at the pool's edge, and the seed draws among them; the
  weights record's `tied_at_edge` names them, as the search's record names its tie, though the two
  draws are separate and need not keep the same setting. A pool already recorded is kept while it is
  still one the rule could draw, so a `--rescore` never moves it. No threshold moves on fewer than
  500,000 scoring units (people, sessions or occasions), and the pool and the task view choose
  nothing.
- **A generic scikit-learn model that chooses a setting on its own training data is refused.** The
  `sklearn` and `sklearn_regressor` models refused an estimator choosing on rows it holds out from
  its own fit (a class named `*CV`, early stopping turned on); they now also refuse one choosing on
  the training rows themselves by a criterion: `LassoLarsIC` (its penalty by AIC or BIC),
  `BayesianRidge` and `ARDRegression` (their regularisation by the marginal likelihood), and
  `GaussianProcessRegressor` unless given `"optimizer": null`, which keeps its default kernel's
  settings at 1.0, and `GaussianProcessClassifier` given a kernel (only a spec written in Python can
  give one) unless given `"optimizer": None` (`riseup.models.tabular.models.CHOICES_ON_FIT_DATA`).
  Each refusal names what to give instead. An experiment naming one is refused when it is run, a
  rescore included. What was recorded before is read as recorded: a model already kept still loads
  and applies, and a recorded experiment's rows are still read back, so the Results tab keeps its
  per-model views. An
  optimiser's test of convergence on the training loss (`tol` with `n_iter_no_change` while early
  stopping is off, as `SGDClassifier` and `MLPClassifier` do by default) compares no candidates
  and stays allowed.
- **An explanation (`python -m riseup.run.explain`) stopped part-way continues where it stopped.**
  Each round's rows are kept as the round is explained, so the same command, run again without
  `--overwrite` after a stop, a crash or the computer running out of memory, explains only the
  rounds not finished, and writes the files an uninterrupted run writes (an explanation of a single
  model has no finished round to keep, and starts again); `--overwrite` starts afresh. The rows kept
  by an explanation that no command can continue, because its model was fitted again since, are
  removed when the next explanation of that model starts. For a neural network, `--dry-run` states
  the memory the largest round's arrays alone will hold, and what standardising them adds on top
  (permutation importance shuffles each input in place, without a copy of the arrays); a round above
  `--memory-limit-gib` is refused before anything is explained. An explanation read back no longer
  holds its local attributions whole: each figure reads only the rows and columns it draws, under
  half the memory on a large explanation. The one figure reading every row of its method and output
  is each method's heatmap of people, which ranks the inputs by their mean push over every window.
  No explanation's identity or value changes, and an explanation already written is read as before.
- **The interval across the parts reaches clusterings and an explanation's own score.** Under
  nested cross-validation, the Results tab now shows Nadeau and Bengio's corrected interval beside
  the people interval for a clustering's AMI, ARI and cluster AUROC (none beside a criterion that has
  no people interval, such as the silhouette), as it already did for a model's scores; and
  `python -m riseup.run.explain` prints it on its own line after an explanation's `score`, where the
  score was computed across the rounds. It is computed when read from the scores of each part
  already stored: no file, value or identity changes.
- **With one layer, the LSTM's `dropout` defaults to 0, and a dropout one layer would ignore is
  refused.** In `lstm` and `lstm_regressor`, `dropout` is PyTorch's LSTM dropout, applied between
  stacked layers only, so at the default `n_layers` of 1 it never did anything; left out, it is now
  0 with one layer, where it was 0.1. A `dropout` above 0 with `n_layers` 1 is refused when the
  experiment is loaded, fixed or searched; a search drawing `n_layers` and `dropout` together is
  allowed. No fit changes, but the identity of each one-layer round fitted at the default changes,
  since it holds every setting the round ran with.
- **`CalibratedClassifierCV`'s folds are grouped by person.** On the generic `sklearn` rung, its
  calibration map is now fitted on people its base estimator was not fitted on: its folds are
  scikit-learn's `StratifiedGroupKFold` by person, where they were stratified folds of rows, so
  with several windows per person the map was fitted on windows of people the base estimator had
  seen. Its `cv` is the number of folds, 2 or more (5 if left out), and any other value is refused,
  as is a fit whose people the folds cannot divide (fewer people than folds, or a fold without a
  class). Fitting such a model again changes its probabilities, and every score read from them. A
  round's identity does not change, so a round already fitted is read back as it was: run the
  experiment again with `--overwrite` to fit it on the grouped folds.
- **Study design's warning on a group with few people in some folds no longer advises a way of
  choosing.** Under nested cross-validation, the Study design tab warns where a group has fewer
  than 10 people in some folds, naming the folds with their counts, and points to step ① of the
  Models tab, which asks how each round chooses its model and shows how many people of each group
  one fold holds. The advice to choose by cross-validation over the remaining folds is gone from
  the warning: step ① gives its advice, the same for every study of labels or values, with no
  threshold. Under Hold-out, the warning on the model-selection set now says the choice depends
  heavily on who the few people are, where it called the choice unreliable. 10 is RISE UP's own
  rule of thumb for drawing attention to a small group, not a published threshold, in these
  warnings and in the Results tab's warning on a small category alike. Every such warning still
  refuses and hides nothing, and nothing an experiment writes changes.
- **The dashboard calls choosing by cross-validation over the remaining folds steadier, as its
  advice does.** Under nested cross-validation, the Study design tab's caption and the Models tab's
  caption for that answer called it, on a small dataset, "the more reliable of the two"; they now
  say it is the steadier of the two, the words of the advice above the Models tab's question:
  averaging the choice over several folds is steadier than choosing on one, and the captions claim
  no more than that. Nothing an experiment writes changes.

### Deprecated

- **`signal_column`** of `build_daily_table`, `compute_daily_validity` and
  `extract_canonical_tables`: no column of the daily table depends on it. Giving it warns
  (`FutureWarning`) and it is ignored; it will be removed in a later release. No value changes.

### Removed

- **The option `--allow-small-cohort`** of `riseup.run.windowing` and `riseup.run.pretrain`, which
  no longer did anything but stop the command.
- **Two texts and some submodules from what a star import brings**: `riseup.experiments` no longer
  offers `NO_BALANCE_REPORT` and `UNDECIDED_VOTE`, and `from riseup.preprocessing.sensors.eda import
  *` (and `bvp`) no longer brings the submodules. Import a submodule by its name.

### Fixed

- **The hour at which L5 or M10 starts is the earliest of those that tie.** When two runs of hours
  have the same mean, a rounding error could make the later one win. `L5_onset` and `M10_onset` now
  give the earliest, as documented: in the demo studies this changes 4 windows in 20,240. `L5`,
  `M10` and the relative amplitude do not change.
- **A peak time of midnight is 0.0.** A cosinor's acrophase could be stored as 24.0 by a rounding
  error; it is now always below 24.
- **`sleep_onset`, `wake_time` and `midpoint` are exact.** They could be off by a fraction of a
  microsecond, enough to count the minute that starts at waking as part of the night. Rebuilding
  changes them by that fraction.
- **Digit-only identifiers keep their leading zeros in a CSV or TSV feature set.**
  `read_feature_tables` returned `"007"` as `"7"`, and could return a session `"01"` as `"1.0"`. The
  files were right and need no rebuild.
- **One name given where a list is needed is refused, with the list to pass.**
  `read_feature_tables(participant_ids="007")` returned no rows. It now raises `TypeError`, as does
  `tables="daily"` there and in `read_canonical_tables`, and `columns="steps"` in the latter.
- **Reading an unfinished feature set gives a warning** (`RuntimeWarning`), where the participants
  written so far were returned without a word.
- **A share of an hour outside 0 to 1 is refused.**
  `extract_classical_features(min_wear_fraction_per_hour=...)` and `--min-wear-fraction-per-hour`
  accepted any number; above 1, no window had circadian features.
- **`write_label_file` makes every check before it writes.** A refused call no longer leaves a label
  file without its catalogue entry, and what a dry run accepts, the write accepts.
- **A label catalogue that is not valid JSON, or has no `files`, is refused with the reason**
  instead of a Python error.
- **`read_covariates` reads whole numbers in `value`**, and dates that a parquet file stores as
  dates, as timestamps at any precision or as full ISO text. They used to be refused.
- **`list_splits` no longer lists the matched sets that a replaced split left behind**, and
  `freeze_split` names the program that froze a split RISE UP did not freeze.
- **The dashboard says "drawn by RISE UP" only of splits RISE UP drew.**
- **The refusals `riseup.run.labels` and `riseup.run.split` print name the command's options**, such
  as `--overwrite`.
- **With `--wear-method detach`, a session in which the device was never worn no longer stops its
  participant.** The whole session is recorded as not worn, and a warning names it.
- **An experiment with a `sklearn` or `sklearn_regressor` model that does not name its estimator is
  refused when the file is read**, with the reason, instead of stopping with a Python error. A
  search cannot choose between estimators: list each as a model of its own.
- **The descriptions of several functions** named one Empatica device where both are read, and gave
  another date for a night than the tables hold.
- **A feature set can no longer be marked complete with people missing from it.** A run of
  `riseup.run.windowing` that continued a feature set with another `--batch-size` looked only for a
  part saved under each batch number it planned. After `--batch-size 5 --shards 0`, the same command
  at the default batch size computed nothing and marked the set complete with the first five
  participants. A run whose batches are not those the set was started with (another batch size, or
  other participants) is now refused before any epoch is read, with an exit code of 1 and a message
  that names what differs. Run it with the values the set was started with, or add `--overwrite`. A
  set already marked complete in this way is read as unfinished, so a model run refuses it: finish
  it with the batch size it was started with. A complete set is read as before, and no value
  changes.
- **An unfinished feature set in csv or tsv files can be resumed when its participants' ids are
  numbers with leading zeros.** The list of who is in each batch was read back as numbers, `007` as
  7, and the resume was refused.
- **A cloud location given without `filesystem` is refused by the label and split functions.**
  `list_labellings`, `read_labelling`, `write_label_file`, `list_splits`, `read_frozen_split` and
  `freeze_split` took a location such as `gs://bucket/study` as a folder of this computer: reading
  found nothing there, and writing put the file in a local folder named `gs:`. Each now raises
  `ValueError` before it reads or writes anything, as `read_canonical_tables` and
  `read_participants` do.
- **Under `--wear-method detach`, a session shorter than five minutes is set aside instead of
  failing its participant.** DETACH judges wear over windows of five minutes and cannot judge a
  shorter session, so a session long enough to fill one epoch but shorter than five minutes failed
  its whole participant in `riseup.run.axivity`, `riseup.run.e4` and `riseup.run.eplus`, and in
  `extract_epochs` and `extract_canonical_tables`. Such a session is now set aside, as one shorter
  than the hour is under the default method: it is named in a warning and in the quality record
  (`sessions_set_aside`, with the reason `--wear-method detach judges wear over a window of 5
  minutes, longer than this session, so it cannot judge this session`), the participant's other
  sessions are processed, and a participant with none left is refused. The five minutes are
  counted in samples as the library counts them, at the rate it is given (at 25 Hz, 7,499 samples
  are set aside and 7,500 processed), so exactly the sessions it cannot judge are set aside. No
  value or identifier changes for a participant that built before: such a participant failed.
- **A model run that cannot write where its results go is refused before it starts.** An
  experiment whose `analysis/` folder this account cannot write (one another account made, or, on a
  folder shared read-only, one not made yet) trained every round and then stopped with a Python
  error when it wrote its record. Before it trains anything, a model run (`riseup.run.experiment`,
  `riseup.run.apply`, `riseup.run.embed`, `riseup.run.pretrain`, `riseup.run.predict`,
  `riseup.run.explain`) now checks, on any dataset folder, that it can write its run directory under
  `runs/` (or the folder given for its output) and, for an experiment, `analysis/`. Where it cannot,
  it is refused in one line with the exit code 1, naming the folder that keeps it out:
  `REFUSED: this run cannot write its results: …` on a dataset folder it can write, and
  `REFUSED: this run cannot register as reading the dataset: …` on one it cannot. A folder another
  account made inside one it can write (a round's folder under `runs/`) is still found only when the
  run writes there. No value, and no run or experiment id, changes.
- **What is made from a build that never recorded itself as finished names that build.** A build
  stopped after writing its tables leaves its build record open, and RISE UP still reads those
  tables. Normalisation statistics, fitting, clustering and apply experiments and their rounds,
  applications and embedding runs made from them recorded an unknown build: statistics were reused
  after a rebuild, and the same experiment on two such builds had one id and shared its rounds.
  They now record that build's id under `unfinished_build_id`, beside a null `canonical_build_id`,
  and a feature set, normalisation statistics or an embedding run is compared with the folder's
  last build, finished or not. What moves: the ids of those experiments, rounds, applications and
  embedding runs made on a build that never recorded itself as finished, and the new key in the
  statistics and records made on one. Nothing made on a finished build, or on a folder with no
  build record, changes: no id, no stored value. A record written before the key existed reads as
  before, its build unknown. Novelty experiments, pre-training, prediction and explanations still
  read only a finished build: on an unfinished one their ids carry no build.
- **The dashboard names the build a feature set read before that build finished.** Under
  **Settings of each feature set**, on the Preprocess tab's Features part, a set computed while the
  build of the canonical tables had not recorded itself as finished showed no build. The row, now
  called *build of the tables*, shows that build followed by *(unfinished when this set began)*,
  and *unknown* for a set that recorded no build. Every build in the row is shown by the first
  twelve characters of its identifier, as Settings used names the build of the tables, so the two
  can be matched. Nothing stored changes.
- **`progress=False` silences every bar of `riseup.experiments.run`.** The scoring step's bar
  ("evaluate · unmatched") was shown whatever it said.
- **`riseup.experiments.apply` and `riseup.run.apply` refuse a kept model of online novelty
  detection** (under development), which learns each person from their own past days, when they
  plan, before anything is read: applying one is not built yet, on any dataset folder. A kept model
  this version does not hold is refused there too, where a dry run printed a plan for it.
- **A calibration curve is drawn on the people drawn from the population only.** The Results tab
  drew a classification's calibration curve on everyone scored, whatever the Sampling answer, while
  the Brier score, which depends on how common each group is in the same way, is computed only on
  people drawn from the population. The curve now reads the same people: everyone where they all
  were, the marked part where only that part was; under a case-control answer it is not drawn, and
  the tab says why. `riseup.analysis.curves.calibration_curve` takes the task's `representative`
  and refuses to draw where it names nobody. No file, value or identity changes.
- **On macOS, a thread count you set no longer crashes XGBoost beside PyTorch.** The guard limiting
  OpenMP to one thread where the two runtimes meet set `OMP_NUM_THREADS` only where it was unset, so
  a value above 1 set by the user crashed exactly as the default does. It now sets it to 1 whatever
  it was, before XGBoost is imported, as the guard for PyTorch imported after skdh now does too, and
  the warning names the value it replaced; a value of 1 is left alone. No value or identity changes.
- **`riseup.run.windowing` refuses an epoch length or a signal the folder cannot give in one line**,
  with the exit code 2, before printing its settings: an `--epoch-length-s` the folder holds no
  `epochs` table at (the line names the lengths it does hold), and a `--signal-column` that is not a
  column of the `epochs` table. Each printed the settings and then a Python traceback, with the exit
  code 1. A column that holds no numbers (`source`, `timestamp`, `wear_flag`) is refused as a signal
  the same way, by the command and by `sweep_windows`: a dry run said it would write such a set, and
  the run then failed every participant, or swept a flag as if it were a measure.
- **An explanation scored by a per-class metric (`auroc_ovr:<class>`) gives its permutation
  importance as numbers.** The score and every draw were NaN, since every class's scores reached a
  metric that compares one class with the rest; they are now read as model selection reads them,
  that class against the rest, the people drawn within every class as an experiment draws them. An
  explanation run with such a metric before this change gave NaN where it now gives a number; no
  other value changes.
- **No command rewrites what a model is reading.** An experiment, an application of a kept model or
  an embedding could find the tables, feature sets or label files it was reading deleted or
  rewritten by a rebuild with `--overwrite`, `riseup.run.coverage --apply`, a feature sweep or a
  label file written again, and fail or read part of two builds. While it runs, a model run now
  keeps a small file of its own in `_READING/` at the top of the folder, naming what it reads: the
  tables, and the label files, split and feature sets it reads. A command that would write one of those
  refuses to start, with `REFUSING TO START` and the exit code 4, naming what they share, the model
  run's command and the folder it writes to; a model run refuses in the same way while a command is
  writing what it reads. A command writing something else (a feature set of another configuration,
  a new label file) runs beside it, and several model runs may still read one folder at once. A file
  left by a model run killed on another computer is cleared with the command the refusal prints. A
  model run on a dataset folder this account cannot write (one shared read-only) cannot leave that
  file: it runs all the same, with a warning, where it can write the folders its results go to,
  and is refused in one line (exit 1) where it cannot. A folder that can be written but still
  cannot be marked (a `_READING` folder another account made, a full disk), or one whose rights
  this computer cannot see (Windows, a cloud bucket), is refused in one line too. No value, and no
  run or experiment id, changes.
- **`WASO_epoch` counts only the wake between a night's first and last epoch asleep**, the standard
  definition and scikit-digital-health's own (`WakeAfterSleepOnset`), and is missing on a night with
  no epoch asleep; it counted every epoch awake in the sleep period. Rebuilding changes `WASO_epoch`
  on the nights with wake in the sleep period before the first or after the last epoch asleep, and
  on the nights with none asleep.
- **A filled hole's `enmo` and `mad` are missing**, where they were computed from the values the
  hole was filled with; an epoch partly filled takes them from its recorded samples only, and
  `wear_flag` stays false there. Rebuilding changes `enmo` and `mad` in the epochs that hold a hole;
  a recording without holes is unchanged.
- **Pulse-rate variability is measured on each stretch between holes** in the recording, as the
  pulse rate already was, so the interval across a hole no longer counts as a beat interval;
  `summarise_episode` takes the holes as `breaks_s`. Rebuilding changes the `prv_*` columns of the
  nights that hold a hole; a recording without holes is unchanged.
- **`aggregate_epochs` keeps unknown wear unknown**: a longer epoch whose shorter epochs' wear is all
  unknown (`<NA>`) gets `<NA>` wear and minutes, where it was written as not worn, and the result can
  be aggregated again. The device commands always know wear, so their tables do not change.
- **Resuming an unfinished build with another `--batch-size`, or with other participants, is
  refused**, naming each difference, where it could report the tables complete with participants
  missing; `--workers` may still change. A build in which every participant was refused holds
  nobody, so running a command on it again starts a new build, with that command's settings and
  participants, rather than being refused. No value changes.
- **Dates in a csv or tsv participants file are no longer guessed.** A date column (`timestamp`,
  `label_start`, `label_end`) is read only from a full calendar date in ISO 8601, `2025-02-18`, or
  `20250218` for a date alone, optionally followed, after `2025-02-18` only, by `T` or a space and a
  time of day, `09:30` or `09:30:00` with an optional fraction, with no time zone. A value in any
  other form, a year or a year and month alone (`2025`, `2025-02`) or a date written with `/` or `.`
  among them, is reported by row (by `validate_participants_file` and by the device commands'
  folder check), counting the first row of values as row 1, as every message about the file and
  about a label file counts them, and the file is refused, where `20250218` was read as a moment in
  1970 and `03/04/2025` month first, as 4 March, without a word; a parquet file carries its own
  types and is read as before. A participants or label file with a `timestamp` column refuses a row
  where it is empty, reporting it as missing. A file that 0.1.0a2 read correctly, with its dates in
  the forms above, reads the same; a date in another form that 0.1.0a2 happened to read correctly
  (`2021-3-5`, `2021/03/05`, `5-Mar-21`, `2021-03-05T10`, a value with a leading space) is now
  refused, with its row named.
- **`validate_participants_file` given a file** rather than a folder returns that as its reason,
  where it raised `NotADirectoryError`. No value changes.
- **An E4 stream file of no bytes no longer fails its participant**: it is read as a stream with
  no samples, as a file holding its header alone already was (an empty `TEMP.csv`: the session is
  processed without temperature), and the folder check lists every stream file that holds no
  samples. Rebuilding changes values only for a dataset holding such a file, whose participant is
  now built.
- **`riseup.run.coverage --epoch-length-s 0`** is refused as a bad option, where it planned every
  epoch length. No value changes.
- **The dashboard's Preprocess tab** checks every command it shows with the command's own option
  checks before it runs, so a setting every participant would fail on is said under the command and
  the button waits, and a command refused as it starts is shown by its error line alone; asks for
  the source label when the folder's description gives no `Acronym`; says when a build left every
  participant out, with the reasons, and offers to build again with other settings; reads Ctrl-C as
  a stop; and gives each temperature range one label. Its out-of-memory advice is to resume at a
  lower effort level. The Dataset tab lists a blank `Acronym` as missing. No value changes.
- **Axivity `.CWA` files** (the extension in capitals) are found on macOS and Linux, where they were
  missed. Rebuilding adds the sessions they hold.
- **The `ho2025` pulse quality method and the Charlton peak detectors run**, where they stopped with
  a `TypeError`: NeuroKit2 takes their sampling rate as a whole number, which they are now given.
  Nothing that ran before changes.
- **A stuck accelerometer axis no longer spoils a recording's calibration** (a known limitation of
  0.1.0a2). The autocalibration now uses only the still periods that read between 0.5 and 1.5 *g*
  (a still sensor reads about 1 *g*), so hours with an axis held at the top of the sensor's range
  stay out of the fit, and a fit that would change an axis's scale by more than 0.2 is not applied.
  On recordings whose still periods all read about 1 *g* nothing changes. The stuck stretches
  themselves are left as recorded, so ENMO reads far too high there (about 1 *g* on an E4): the
  quality record now says how much of a recording they are (above), and leaving such a recording
  out stays the study's decision. Rebuilding changes the values of the recordings whose fit
  changes.
- **A build that wrote every table but stopped before recording itself as finished** can now be
  finished by running its command again, without `--overwrite`. Experiments run on that dataset
  afterwards get new ids, so their models are fitted again. No value changes.
- **The dashboard's Preprocess tab finishes such a build**: it offers **Record the build as
  finished**, which runs the build's own command again with the settings it was started with and
  without `--overwrite`, where it offered only to rebuild the tables. Before offering anything for a
  build that stopped, it checks what that command would do with the tables that build writes: it
  resumes a build that has not written them all, even where the folder's other tables read as
  finished, unless the command would refuse the resume (the build was started with another version
  of RISE UP, say); where the command could not record the build as finished (the tables are an
  earlier build's, say, or its coverage table is still to add), the tab says why, in its own words,
  and offers the rebuild or that step. A resumed build runs on the folder shown, even where it was
  copied from the one the build was started in or its command named no folder. No value changes.
- **On a folder read as your own tables, the Preprocess tab's summary of a build that stopped names
  the command to run again**, since the **Check my tables** page offers no build step: it said to
  resume the build or rebuild the tables "below". The pages that build tables say it as before.
- **The build record and the E4 and EmbracePlus reconciliation files are written whole**: a run
  killed, or a disk that fills, while one is written leaves the file as it was, where a half-written
  build record read as none and the next run started a new build over the tables already written.
  No value changes.
- **The marker a run holds on a dataset folder, and the other small files a run writes there, are
  written whole too** (a table's completion marker, a quality summary, a feature set's settings, the
  EmbracePlus index's manifest): a run killed while writing one leaves no file or the earlier one,
  never an empty or half-written one. An empty marker, left by a run killed as it took it, refused
  every later run until it was cleared by hand; on a drive that makes no hard links (some network
  and FAT-formatted drives) the marker is still created first and written after, as before. No
  value changes.
- **The dashboard's Explore tab shows an EmbracePlus recording's samples only under the rule its
  tables were built with**: where an unfinished build was started with another shortest block kept
  (`--min-block-s`) than the last run to reach its end, it cannot tell which the tables hold, and says
  so rather than draw them under either. No value changes.
- **A set of windowed features can no longer mix two builds of the tables**: one begun after such a
  build has to be computed again once the tables are rebuilt, and is never continued. No value
  changes.
- **Plain messages where Python's own were given**: `build_daily_table`, `compute_daily_validity`
  and `extract_canonical_tables` refuse a `min_wear_fraction_per_hour` that is not a number
  (`None`, text) with a `TypeError` naming the setting, where `None` raised Python's own `float()`
  error and text that is not a number a `ValueError`, and text that is (`"0.5"`) is now refused
  whether or not the table is empty, where an empty one was returned; `True` and `False` are
  refused there too; `aggregate_epochs`, `wear_from_coverage` and
  `resolve_wear_threshold_minutes` refuse a `min_valid_fraction` that is `True`, `False` or text
  with a `TypeError`, where `True` and `False` were read as a share of 1 and 0 and text that is a
  number (`"0.5"`) was read as that number; `extract_canonical_tables` names `aggregate_to` when
  it refuses it, where it named `target_epoch_length_s`; `min_temperature_coverage` and
  `min_night_coverage_fraction` outside 0 to 1 are refused as "a share from 0 to 1", where the
  message said "1 or less", as are `min_eda_coverage` and the pulse windows' shares, and so the E4
  and EmbracePlus commands' refusal of a `--min-eda-coverage` above 1;
  `read_canonical_tables(participant_ids="sub-001")` asks for a list; `read_participants`
  and `validate_participants_file` on a folder that does not exist say so; and the message for a
  `label_start` or `label_end` not written as a date no longer suggests a time of day, which the
  check then refuses. No value changes.
- **A resume refused for other settings names each setting as you type it**:
  `--min-valid-hours-per-day: started with 16, now 10`, where it printed the Python name and value
  (`min_valid_hours_per_day: started 16, now 10`); a setting no option sets is named in words (the
  calibration's, the device's, and on EmbracePlus the segment index's, such as `the segment index's
  --gap-hours (riseup.run.eplus_materialize)`), and a value reads as it is typed (`0.05 60` for a
  range, `on` or `off` for a switch); a resume refused for another batch size says
  `--batch-size: started with 1, now 5`. The build record and its fingerprint are unchanged. No
  value changes.
- **The folder checks name columns and files in words**: `participants columns: has participant_id,
  session_id, timezone.`, where they printed Python lists (`['participant_id', 'session_id',
  'timezone']`); so too the columns a participants file lacks, the keys an Axivity `meta.json` must
  declare or lacks, the files of a folder that holds several participants files or one in a format
  not read, the E4 recordings described two ways or with no time zone, and the columns of an
  EmbracePlus segment index another version wrote. Every device command's folder check prints them,
  and `riseup.run.check_tables`. The checks of the tables themselves do too, where a table, a
  participants file, a covariates table or a feature set lacks a column (`epochs: missing required
  column(s) wear_flag. Required: participant_id, session_id, …`) or repeats its key, which is named
  as the pages write it, one column bare and several in brackets (`key (participant_id, date) must
  be unique`); so do the label span's columns, the epoch lengths a table holds, the columns a
  `columns=` read asks for that a table does not declare, the covariates' dictionary and covariate
  sets, and the participants dictionary's formats (`known: bids_uri, boolean, …`) and its Levels
  that give no description. A value a file holds is quoted, its list unbracketed (`holds value(s)
  'x' that its Levels do not list …; Levels list 'f', 'm'`). The pandas call a duplicate-key
  refusal suggests stays as code. No value changes.
- **The EmbracePlus commands say *session***, as the pages do, where they said *deployment*:
  `riseup.run.eplus`'s reconciliation table (`Session reconciliation at …`, `sessions in the
  index`, `USABLE sessions`), its dry run, its refusal of a participant with no usable session and
  the adapter's warnings; `riseup.run.eplus_materialize`'s summary, `--status` and `--help`, whose
  counts now agree with their number (`1 session`, `2 sessions`; `1 code`, `1 visit row`). The
  names on disk keep the word: `cache/deployments.parquet` and its `deployment_id` column, the state
  `extra_deployment` and `eplus_deployment_reconciliation.json`. The reason recorded for a
  participant every one of whose sessions was refused (`participants_refused` in the build record)
  now says `every session of this participant was refused`; a build resumed across the change
  holds both wordings. No value changes.
- **A build on two or more workers (`--workers`) no longer stops with a `KeyError`** when a
  participant finishes while the previous batch is being written; 0.1.0a1 and 0.1.0a2 have this
  defect. Nothing wrong was stored: the same command run again without `--overwrite` resumed the
  build. No value changes.
- **The skin conductance and pulse rates in the build record are the device's**:
  `sampling_rates_hz` and `device_sampling_rates_hz` hold the rate the device records `eda` and
  `bvp` at, never one measured from the samples' times, which on an EmbracePlus could put 3.999 Hz
  beside 4 Hz. The measured rate stays in the quality record. A folder's record holds the corrected
  rates once the folder is built again with `--overwrite`; no value in the tables changes.
- **`--reconcile-only` into a folder whose build has not finished** (`riseup.run.e4`,
  `riseup.run.eplus`) writes the reconciliation file as that build would now, at its own settings
  and with the participants it has refused so far, where it rewrote the file with the command's
  default settings; a finished build's file is left as it is (above). The command is refused while
  another run is writing the folder. No value changes.
- **`riseup.run.eplus_materialize` refuses a stale segment index in one line** starting
  `REFUSED:`, and its folder check no longer calls the index current beside it. No value changes.
- **`riseup.experiments.run` returns its tables with the experiment's id.** The `results`,
  `paired`, `balance` and `trials` tables in what it returns (`scored`) held `"pending"` in
  `analysis_id`, while the files written held the experiment's id; both now hold the id. Nothing
  written changes.
- **`riseup.experiments.task_view` ranks the selection levels `person` and `participant`
  together.** The two words mean the same level, one score per person, but an experiment that
  chose at one and an experiment that chose at the other were ranked in two groups, each counting
  only its own experiments. Both are now shown as `person` and ranked as one, and
  `riseup.experiments.experiments_view` lists the level as `person` too, so
  `python -m riseup.run.leaderboard`, which prints both, gives one experiment one word; each record
  still keeps its spec's own word.
- **A descriptive experiment whose model runs under several seeds is recorded.** It trained every
  round and then stopped with "NOT SCORED: marks names no (role, choice) for rung
  '<model>@seeds'", because the row averaging the seeds had no role in the leaderboard; it now
  takes its model's, as under the protocols that choose.
- **`riseup.experiments.experiments_view` counts each model once in `n_rungs`.** A model run with
  several seeds counted once in an experiment that chooses, but once per seed in a descriptive
  one; it now counts once in both.
- **`riseup.run.apply` says a kept model that reads embeddings cannot be applied yet.** Its
  refusal said the embedding run "cannot be read on another root", though it refuses such a model
  on every dataset folder, the one it was kept on included.
- **A kept model applied to its own cohort says where its scores are read.** The note printed by
  `riseup.run.apply` and recorded in the application's manifest (`same_cohort`) said the scores
  "are no estimate of its performance", though over the people the model's experiment held out for
  evaluation they are that experiment's own estimate. It now says the scores may be read only over
  those people, "if it held any out" (a final round of a nested cross-validation and a descriptive
  model held nobody out), since the application's rows hold everyone, and that read there they are
  that experiment's own estimate; it calls the folder the dataset folder rather than the target
  root.
- **`riseup.experiments.read_experiment` names an id that is not an experiment's.** Given a
  cluster comparison's id (`cc-…`), it said "an experiment record needs its units record"; it
  now says the id is a cluster comparison's and names `read_cluster_comparison`, and refuses any
  other id that is not `ex-` followed by 16 hexadecimal digits before reading anything.
- **The Results tab's ROC caption no longer calls a pooled curve's area the table's AUROC.** Under
  nested cross-validation the curve pools every held-out part's scores, while the table shows
  the mean of each part's own AUROC; the caption now says the two may differ. On the evaluation
  set of a single split it still says they are the same.
- **The dashboard and its guide define a trivial baseline by what it reads.** The Models tab, the
  Results tab and the glossary said a trivial baseline "reads no wearable data", and `GUIDE.md`
  that it guesses "from the labels alone"; it reads neither the wearable data nor any other table,
  and predicts from the training set's labels alone or at random (random scores read no labels
  either). Every one of them now says so.
- **A nested experiment's record makes no absolute claim about its estimate.** Under an inner
  hold-out, the statement on the kept model (`final_round.statement` in the record, and in each
  kept model's record) called the rounds' estimate "conservative, never optimistic"; it now says
  only what differs: the rounds measure a choice made on fewer people than the kept model's. The
  Results tab's paragraph on such a kept model says the same, where it ended "cautious, never
  flattering". The experiment's id does not change.
- **The refusal of a label-free model in a supervised experiment names only the clustering task**
  as where such a model is admitted.
- **`riseup.experiments.run` refuses `rescore=True` with `overwrite=True` before reading
  anything**, naming both, as the command refuses `--rescore` with `--overwrite`. It failed later
  with a message that named neither.
- **`riseup.run.embed --overwrite` no longer replaces a set an experiment is reading**: it refuses
  to start, naming the experiment, with the exit code 4. While it replaces a complete set it marks
  the dataset folder as being written, naming the set, so that no experiment starts reading that set
  and no other command writes the folder until it ends. Computing a set not yet complete, or
  resuming one, marks nothing. On a folder this account cannot write, replacing a complete set is
  refused in one line (exit 1). No value changes.
- **`riseup.run.embed` names its own option when the weights are not on the computer**, and gives
  their size once, in mebibytes. Its dry run's `would be refused` line quoted the message of the
  function that looked for the weights, which named a Python call and gave the size a second
  time in megabytes (478 MB beside 455.8 MiB for Chronos-2). That function's own message now gives
  the size in mebibytes too, and it raises `riseup.models.foundation.weights.WeightsNotCached`, a
  new subclass of `WeightsUnavailable`, so a caller catching the latter catches it as before.
- **`riseup.run.embed`'s completion line gives both reasons a window gets no vector**: a channel
  never recorded in the window, or, for MOMENT and PAT, which read blocks of values, no block of a
  channel recorded whole. It gave the first reason for every such window, and so did
  `riseup.run.experiment`'s plan and the Models tab, which now give both too.
  `riseup.models.foundation.base.facts` returns `whole_blocks`, whether a model reads blocks of
  values.
- **A write over the byte budget is refused as a write.** `riseup.run.embed` prices both the
  epochs it reads and the tables it writes against `--byte-budget-gib`, and refused an oversized
  table saying the run "would read" it. It now says "would write"; the Models tab says the same.
  `budget.refusal` takes `writes=True` for this, and a write that could not be priced is said as
  a write too, on a `gs://` folder as on a local one ("could not be priced through the VM: how much
  it would write is unknown"), where the Models tab read it as a read of the dataset.
- **`riseup.run.experiment --dry-run` says why a final round is `unresolved`.** Its note named
  only a search's rounds, though every final round of a nested cross-validation is unresolved
  too, its setting chosen as the run goes.
- **`riseup.run.learners --help` explains every value the list prints.** It said `?` under
  `weights` means the estimator decides when it is built, which holds only for the generic
  scikit-learn entries (the networks weight their loss); that `no` under `labels` means
  pre-trained, though the clustering models print it too; and it left the night summaries out of
  what a table holds.
- **`riseup.run.experiment` run again on a recorded experiment prints its lines in order through a
  pipe**, the summary before the refusal, as in a terminal.
- **The commands name the folder they read a "dataset folder".** `riseup.run.labels`, `split`,
  `experiment`, `embed`, `predict`, `pretrain` and `apply` printed it as `store root` (`apply` as
  `target root`), and these and `compare_clusters` and `leaderboard` said "could not resolve a
  store root" when they could not find it. `labels` and `split` print their other labels two
  characters wider to fit the new one. `--data-root`'s help says the same in `embed`, `predict`,
  `pretrain` and `split`, and so do the refusals `apply` prints for a kept model ("the dataset
  folder's labels", "...epoch table") and its notice on device models. The reason printed after
  "could not resolve the dataset folder:" says it too (`no dataset folder was given, and there is
  no default one: name it with --data-root, …`; `… so there is no default dataset folder here`),
  where it said "store root".
- **`riseup.run.compare_clusters --help` says what two launches of one comparison at once do**:
  the one that comes to write second stops with exit 3. It said the later one's record stands.
- **PAT's card follows its paper on the wrist device's value.** It said the wrist-worn device's
  values were "movement units in its three directions"; the paper says only that the three
  directions were summed into one value a minute, and names no unit. The card now says so, and
  credits the MIMS unit to NHANES's documentation.
- **An experiment spec the scoring would refuse is refused when it is read**, by
  `riseup.experiments.load`, which `riseup.run.experiment` and its `--dry-run` call, rather than
  after the models are trained: a key in `metrics` other than `report` and `threshold_policy` (a
  misspelt `threshold_policy` was dropped without a word), a `report` that is not a list of names,
  an empty `report` or one naming a metric twice in a clustering or a novelty experiment, a
  `selection.level` other than `unit`, `person` or `participant`, and a `bootstrap` whose `n` or
  `seed` is not a whole number of 0 or more (a fraction was cut to a whole number, and text or a
  negative number stopped the scoring). A spec these checks admit keeps its experiment id.
- **`dummy_cluster` is never searched.** A trivial baseline reads no input, so its settings differ
  only in their random draw, and a search would keep the draw that scored best on the
  model-selection set. A spec searching its `n_clusters` is refused, naming `params`, where it is
  written; `python -m riseup.run.learners` now prints `no` under `searches` for it.
- **What the computer cannot do is refused before any model is trained.** `riseup.experiments.run`
  and `riseup.run.experiment`, its `--dry-run` included, refuse a `device` the computer does not have
  where a model is a network, and a network whose arrays are estimated above the memory limit, once
  the experiment is planned: both were refused only at the network's turn, after the models listed
  before it were trained and saved. An experiment of table or clustering models takes any device,
  as before. `riseup.models.apply.apply` refuses such a device for a kept network once it has
  planned. `riseup.experiments.run` also refuses a path longer than a Windows with long paths off
  allows before anything is written, as the command does.
- **A `CalibratedClassifierCV` model whose folds cannot divide a fit's people is refused when the
  experiment is planned.** On the generic `sklearn` rung, its folds are grouped by person, and a fit
  whose people they cannot divide (fewer people than folds, or a fold without anyone of a class) was
  refused only when that fit began: after the models listed before it were trained and saved, and
  under nested cross-validation after its own earlier rounds. `riseup.experiments.run` and
  `riseup.run.experiment`, its `--dry-run` included, now divide the people of every fit the model
  may make, as the fit does, once the experiment is planned, and refuse with the fit's reason,
  naming the model and the fit (exit 1). A refit or a final round is checked even where the run
  would leave it out, because no setting of the model could be scored. Two kinds of model are still
  checked when they are fitted: one reading an embedding set, whose fits leave out the windows the
  set has no vector for, so their people are known only then; and one whose search draws its `cv`
  or its `estimator`, whose number of folds is drawn only as the search runs. An experiment that
  runs is unchanged: no id, no stored value.
- **No interval across the parts where every part scored the same.** Under nested
  cross-validation, a model whose score was one value in every part (the trivial baseline's AUROC
  of 0.5) was shown the corrected interval "0.500 to 0.500", which reads as certainty; the Results
  tab now leaves it empty, as it does the people interval where no draw can differ. The interval is
  computed when read: no file, value or identity changes.
- **The Models tab says MantisV2's first and last recorded values are held flat to the window's
  start and end**, where it said each gap was filled with a straight line.
  `riseup.models.foundation.base.facts` returns `gap_edges` and `rescales_by`, the facts the tab
  words. No vector, run or identity changes.

### Known limitations

- **0.1.0a1 and 0.1.0a2 can stop with a `KeyError` when a build uses two or more workers**
  (`--workers`). With one of those releases, running the same command again without `--overwrite`
  finishes the build; this release does not stop.
- **A long Axivity recording needs a computer with 16 GB of memory**: a week at 100 Hz takes 8 to 9
  GB.
- **`daily.resting_hr` is always missing**: no device's processing fills it yet.
- **A pulse window needs a mean signal quality of 0.9** (`--prv-min-window-quality`), which is RISE
  UP's own choice: no published value exists.
- The double-click file for Windows was tried by hand on 0.1.0a2, and not yet on this version.
- What 0.1.0a1 listed still holds, except the stuck accelerometer axis, which this release corrects.

## [0.1.0a2] - 2026-12-01

### Fixed

- **macOS without the OpenMP library (`libomp`)**: RISE UP could not be imported and the dashboard
  did not start, because scikit-digital-health imports LightGBM, whose macOS build needs `libomp`,
  which macOS does not include. RISE UP uses no part of LightGBM, so where it cannot load, a
  placeholder now stands in for it. Nothing RISE UP computes changes.

## [0.1.0a1] - 2026-12-01

The first public release, and an **alpha**: commands, settings, file layouts and stored values may
change from one alpha to the next without notice, and a dataset processed with one release may need
processing again with the next.

### Added

- **Preprocessing**: Axivity `.cwa` recordings, Empatica E4 exports and Empatica EmbracePlus
  recordings brought to one common format, the canonical tables (epochs, coverage, intervals, daily),
  with a check that a dataset's tables are complete and well formed, so a dataset already in that
  format can be used directly (`python -m riseup.run.check_tables`).
- **Windowed features**: circadian and descriptive features over windows of days
  (`python -m riseup.run.windowing`).
- **Study design**: label files and frozen participant splits (`riseup.run.labels`,
  `riseup.run.split`).
- **Models and analysis**: classification, regression and clustering; frozen foundation models for
  time series read through a trained readout; hyperparameter search; hold-out and nested
  cross-validation; permutation controls; leaderboards; explanations of a kept model, from the
  command line (`python -m riseup.run.explain`; the dashboard does not show them in this release).
- **The dashboard** (`riseup-dashboard`): a no-code front end from opening a dataset to reading the
  results of a study, running on your own machine.
- **Demo datasets** (`python -m riseup.run.demo`, or the dashboard's Dataset tab): three invented
  demo datasets, made on your own machine, one shaped like a long wristband study (for
  classification, regression and clustering), one like an Empatica E4 study with a short recording
  at each of four visits, already processed (for modelling a study of visits), and one like a short
  E4 study as the device's own files (for processing); their differences are planted and have no
  clinical meaning.

### Under development

- **Online novelty detection** (the `state` task) is included and under development: its methods,
  settings and outputs will change, and it is not yet documented. It runs from the command line
  (`python -m riseup.run.experiment`); the dashboard does not offer it in this release.
- **Pre-training** a bespoke model is included in part and paused.

### Not yet supported

- **All of Us**: support for the All of Us Research Program's data will come in a later release.

### Known limitations

- Python 3.14 only.
- scikit-digital-health, a core dependency, publishes wheels for Apple Silicon on macOS 26, for
  Linux on x86-64 and for Windows on x86-64; anywhere else it is built from source, which needs C
  and Fortran compilers.
- MOMENT's library is installed by hand (the README says how).
- ActiGraph `.gt3x` and GENEActiv `.bin` files are recognised but not read: of the raw accelerometer
  formats, this release reads Axivity `.cwa` only.
- **A stuck accelerometer axis can spoil a recording's calibration.** When one axis sits at the top
  of the sensor's range for long stretches, as on some Empatica E4 recordings, the autocalibration
  can accept a fit that shrinks the axes almost to nothing. That recording's ENMO is then close to
  zero, and its wear and sleep can be halved. Such a fit shows as a calibration scale far from 1
  under Explore ▸ Recording ▸ Quality checks, and as `calibration_applied_fit` in the recording's
  quality-check record. Until a later release guards against it, leave such a recording out of the
  participants file.

[0.1.0a6]: https://github.com/RISEUP-Lab/riseup/releases/tag/v0.1.0a6
[0.1.0a5]: https://github.com/RISEUP-Lab/riseup/releases/tag/v0.1.0a5
[0.1.0a4]: https://github.com/RISEUP-Lab/riseup/releases/tag/v0.1.0a4
[0.1.0a3]: https://github.com/RISEUP-Lab/riseup/releases/tag/v0.1.0a3
[0.1.0a2]: https://github.com/RISEUP-Lab/riseup/releases/tag/v0.1.0a2
[0.1.0a1]: https://github.com/RISEUP-Lab/riseup/releases/tag/v0.1.0a1
