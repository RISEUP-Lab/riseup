"""List the learners: every model RISE UP knows, and what each one can do.

  model       its name, as an experiment's spec writes it
  input       what it reads: a table of named columns (features, window
              checks, night summaries, demographics); an array, the epochs
              themselves; or a stream, one person's days read in order, for
              online novelty detection (under development)
  level       what one prediction covers: a unit (one window), a sequence of
              a person's units, a key (the person or the session a clustering
              learner groups), or each day of a stream
  labels      whether it is fitted on labels: no for a clustering learner, a
              stream learner, or a model pre-trained without labels
  weights     whether it takes sample weights; ? where the list does not say:
              a network, a model for pre-training, or a generic scikit-learn
              learner
  searches    whether a search may try several of its settings
  across      whether fitting it learns from several people
  objectives  what a pre-training run may train it on

examples:
  # Every learner.
  python -m riseup.run.learners

  # Only the learners fitted on labels.
  python -m riseup.run.learners --supervised
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# List the learners: every model RISE UP knows, what it reads and how it is fitted.
#
#     python -m riseup.run.learners
#     python -m riseup.run.learners --supervised
#
# One row per model of ``registry.MODELS`` (``registry.describe_models``):
#
# - **input** -- what it reads: a ``table`` of named columns per unit (features,
#   window QC, night summaries, demographics, calendar, covariates, embeddings),
#   ``array`` the hourly epochs themselves, or ``stream`` one person's days read
#   online (a novelty detector);
# - **level** -- what one prediction covers: a ``unit``, a ``sequence`` of a
#   person's units, a scoring ``key`` (a clustering model), or each day of a
#   ``stream``;
# - **labels** -- whether it is fitted on labels, so a supervised experiment's
#   rung may name it (``--supervised`` lists only these); ``no`` for one fitted
#   without them: a clustering model, a novelty detector, or a model pre-trained
#   without labels;
# - **weights** -- whether it takes sample weights (``per_person`` weighting
#   needs them); ``?`` where the list does not declare it
#   (``ModelSpec.accepts_weights``): a network, which weights its loss; a model
#   for pre-training; or a generic scikit-learn entry (``sklearn``,
#   ``sklearn_regressor``), which asks its estimator when it is built;
# - **searches** -- whether a rung may search its hyperparameters
#   (``registry.search_refusal``; a table or an array model with hyperparameters to set, but
#   never a chance floor, whose settings differ only in their random draw);
# - **across** -- whether fitting it learns from several people
#   (``ModelSpec.fits_across_people``): ``no`` for a per-person detector, which
#   learns each person from their own past, so its experiment chooses on
#   ``task_fit`` and ``task_select`` together;
# - **objectives** -- what a pre-training run may train it on.
#
# Reads no dataset root and writes nothing. Exit codes: 0 done, 2 bad arguments.

from __future__ import annotations

import argparse

from riseup.run import _entry


def _mark(value) -> str:
    return "?" if value is None else ("yes" if value else "no")


def run(args: argparse.Namespace) -> int:
    from riseup.models import registry

    described = registry.describe_models()
    rows = [(key, d) for key, d in described.items() if d["needs_labels"] or not args.supervised]
    # The key column fits the longest key (a regressor's, ``transformer_regressor``), 18 at least.
    width = max([18, *(len(key) for key, _ in rows)])
    print(f"{'model':<{width}} {'input':<6} {'level':<9} {'labels':<7} {'weights':<8} {'searches':<9} "
          f"{'across':<7} objectives")
    for key, d in rows:
        print(f"{key:<{width}} {d['input_kind']:<6} {d['level']:<9} {_mark(d['needs_labels']):<7} "
              f"{_mark(d['accepts_weights']):<8} {_mark(d['searches']):<9} {_mark(d['fits_across_people']):<7} "
              f"{', '.join(d['objectives']) or '-'}")
    _entry.report(n_models=len(rows))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition."""
    parser = argparse.ArgumentParser(description=_entry.help_description(__doc__, "learners"),
                                     formatter_class=_entry.CommandHelpFormatter)
    parser.add_argument("--supervised", action="store_true",
                        help="List only the learners fitted on labels.")
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code."""
    return _entry.run_main("learners", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
