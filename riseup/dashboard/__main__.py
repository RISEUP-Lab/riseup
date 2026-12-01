"""``python -m riseup.dashboard`` -- the same entry point as the console script."""

from riseup.dashboard.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
