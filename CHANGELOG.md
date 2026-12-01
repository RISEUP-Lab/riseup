# Changelog

Every release of RISE UP and what it changed. Versions follow
[PEP 440](https://peps.python.org/pep-0440/); the format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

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

[0.1.0a2]: https://github.com/RISEUP-Lab/riseup/releases/tag/v0.1.0a2
[0.1.0a1]: https://github.com/RISEUP-Lab/riseup/releases/tag/v0.1.0a1
