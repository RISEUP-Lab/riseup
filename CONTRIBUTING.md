# Contributing to RISE UP

Thank you for your interest in RISE UP. This page says how the project is developed, and so how to
help it.

## How development works

RISE UP is developed in a private repository. This public repository holds each release as one
commit, copied from the private one when the release is made, so no development happens here and
its history moves one release at a time.

## Issues are welcome

Bug reports, questions and suggestions are welcome as
[issues](https://github.com/RISEUP-Lab/riseup/issues). A useful report says:

- the RISE UP version (`python -c "import importlib.metadata as m; print(m.version('riseup'))"`),
  your operating system and your Python version;
- what you ran (the command, or the dashboard tab and what you chose on it) and what you expected;
- the full message RISE UP printed or showed.

🛑 **Never put data about participants in an issue**: no recordings, tables, participants files,
identifiers, or screenshots showing individual-level values. If a problem needs data to show it,
describe the data's shape (its columns, types and size), or make a small synthetic example.

A security problem is reported privately, not in an issue: see [SECURITY.md](https://github.com/RISEUP-Lab/riseup/blob/main/SECURITY.md).

## Pull requests are applied by hand, and credited

Pull requests are welcome, but they are not merged here: this repository only receives releases.
When a change is accepted, a maintainer applies it by hand in the private repository, crediting
you as its author (a `Co-authored-by:` line in the commit) and in the
[CHANGELOG](https://github.com/RISEUP-Lab/riseup/blob/main/CHANGELOG.md). The pull request is then
closed with a note saying which release will carry the change.

For anything beyond a small fix, please open an issue first, so we can agree on the change before
you write it. By opening a pull request you agree that your contribution is licensed under the
project's licence, [CC BY 4.0](https://github.com/RISEUP-Lab/riseup/blob/main/LICENSE).

## Working on the code

RISE UP needs Python 3.14 and uses [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/RISEUP-Lab/riseup.git
cd riseup
uv sync                                  # every extra, and the documentation's tools
uv run pytest -q                         # the tests
uv run properdocs build --strict         # the documentation site, into site/
```

The tests that need a real dataset, or material this repository does not publish, skip and say
why. Some comments and docstrings cite pages under `docs/developer/`: those are internal notes,
which this repository does not hold.

The code is formatted with `black` and `isort` (`uv run pre-commit install` runs them on every
commit). Public functions and classes carry type hints and NumPy-style docstrings.

Everyone taking part in the project follows its
[code of conduct](https://github.com/RISEUP-Lab/riseup/blob/main/CODE_OF_CONDUCT.md).
