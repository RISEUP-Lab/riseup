"""Thin wrapper, kept so that this documented path keeps working.

The runner lives in :mod:`riseup.run.e4`, which ships with the package; run it as
``python -m riseup.run.e4``.
"""

from riseup.run.e4 import build_parser, get_args, main, run  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
