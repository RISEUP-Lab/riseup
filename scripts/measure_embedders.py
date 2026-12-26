"""How long a frozen foundation model takes to embed one window, on this machine.

One question: **seconds per window**, for each embedder in
``riseup.models.foundation.catalogue`` whose checkpoint is in the local cache,
on each device asked for (``cpu``, ``mps``, ``cuda``). The windows are
synthetic -- 7 days x 24 hours x 2 channels, with a daily rhythm and 10 % of
hours missing -- so the script reads no dataset and needs no data access. It
multiplies the figure out to a cohort size given with ``--n-windows`` and
prices the embeddings table that many windows would make
(``foundation.cache.price``).

It downloads nothing (a checkpoint not in the cache is reported and skipped),
trains nothing and writes nothing; the report goes to stdout, so no
``OVERWRITE`` guard applies.

    uv run python scripts/measure_embedders.py --devices cpu mps --threads 4
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from riseup.models import openmp

openmp.load_torch_first()

from riseup.models.foundation import base, cache, catalogue, weights  # noqa: E402

#: Settings per embedder for the measurement.
PARAMS = {
    "chronos2": {"pooling": "reg"},
    "chronos3_small": {"pooling": "reg"},
    "chronos3_tiny": {"pooling": "reg"},
    "moment_small": {"pooling": "mean"},
    "moment_base": {"pooling": "mean"},
    "moment_large": {"pooling": "mean"},
    "mantis_v2": {"pooling": "cls", "gap_fill": "linear"},
    "timesfm_2p5": {"pooling": "last", "gap_fill": "linear"},
}


def synthetic_windows(n: int, *, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``(n, 7, 24, 2)`` values with a daily rhythm, and a mask with 10 % of hours missing."""
    rng = np.random.default_rng(seed)
    hours = np.arange(7 * 24)
    rhythm = np.sin(2 * np.pi * hours / 24 + rng.uniform(0, 2 * np.pi, size=(n, 1)))
    steps = np.clip(300 * (rhythm + 1) + rng.normal(0, 40, size=(n, hours.size)), 0, None)
    hr = 65 + 12 * rhythm + rng.normal(0, 3, size=(n, hours.size))
    values = np.stack([np.log1p(steps), hr], axis=-1).reshape(n, 7, 24, 2).astype(np.float32)
    mask = rng.random(values.shape[:3]) > 0.10
    return values, np.repeat(mask[..., None], 2, axis=-1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--embedders", nargs="+", default=sorted(PARAMS), choices=sorted(PARAMS))
    parser.add_argument("--devices", nargs="+", default=["cpu"], choices=["cpu", "mps", "cuda"])
    parser.add_argument("--windows", type=int, default=256, help="windows timed per embedder and device")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4, help="torch CPU threads")
    parser.add_argument("--n-windows", type=int, default=1_000_000,
                        help="a cohort size to extrapolate the time and the table size to")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    import torch

    torch.set_num_threads(args.threads)
    values, mask = synthetic_windows(args.windows)
    print(f"{args.windows} windows of 7 x 24 x 2, batch {args.batch_size}, {args.threads} CPU threads")
    print(f"{'embedder':<16}{'device':<8}{'d':>6}{'ms/window':>11}{'h per cohort':>14}{'table':>12}")
    for key in args.embedders:
        if not weights.weights_available(key):
            print(f"{key:<16}-- checkpoint not in the local cache; skipped")
            continue
        for device in args.devices:
            embedder = catalogue.EMBEDDERS.build(key, n_channels=2, epochs_per_day=24, window_len=7,
                                                 **PARAMS[key])
            try:
                embedder.load(device=device)
            except (RuntimeError, base.EmbedderError) as exc:  # no such device; a model refusing one (MPS_PROBLEM)
                print(f"{key:<16}{device:<8}-- {exc}")
                continue
            embedder.embed(values[: args.batch_size], mask[: args.batch_size],
                           batch_size=args.batch_size, device=device)  # warm-up
            started = time.perf_counter()
            embedder.embed(values, mask, batch_size=args.batch_size, device=device)
            per_window = (time.perf_counter() - started) / args.windows
            hours = per_window * args.n_windows / 3600
            size = cache.price(args.n_windows, embedder.d) / 1024**3
            print(f"{key:<16}{device:<8}{embedder.d:>6}{per_window * 1e3:>11.2f}{hours:>14.2f}"
                  f"{size:>9.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
