# Security policy

## Supported versions

RISE UP is in alpha. Only the latest release receives fixes.

## Reporting a vulnerability

Please do not report a security problem in a public issue. Report it privately, through GitHub's
private vulnerability reporting:
[github.com/RISEUP-Lab/riseup/security/advisories/new](https://github.com/RISEUP-Lab/riseup/security/advisories/new).

Say what the problem is, which version and operating system it affects, and how to reproduce it.
Never include data about participants (see
[CONTRIBUTING.md](https://github.com/RISEUP-Lab/riseup/blob/main/CONTRIBUTING.md)). We will
acknowledge the report, keep you informed while we work on it, and credit you in the release that
fixes it unless you prefer otherwise.

## What RISE UP does that bears on security

- **The dashboard listens on this machine only** (`127.0.0.1`), with no setting to change it, and
  has no login: anyone who can open a connection on the same machine can reach it.
- **It launches RISE UP's own commands** (`python -m riseup.run.<name>`) as processes on the
  machine it runs on.
- **It sends no data off the machine.** It downloads a foundation model's weights from Hugging Face,
  at a pinned commit, only when asked, and a run sends summary metrics to Weights & Biases only when
  it is launched with `--wandb`.
- **Model files are not pickles.** A kept model is saved as safetensors (a network), XGBoost's own
  JSON, or skops (any other table model), and a skops file is loaded trusting only a fixed list of
  types.
- **RISE UP is a research tool, not a medical device**, and is not meant for clinical
  decision-making.
