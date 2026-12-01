"""Convert one published PAT encoder's Keras weights (``.h5``) into a RISE UP checkpoint directory.

The Pretrained Actigraphy Transformer's authors publish their encoders as Keras
weights files (``PAT-{S,M,L}_{29k,21k}_weights.h5``, linked from the README of
github.com/njacobsonlab/Pretrained-Actigraphy-Transformer, CC-BY-4.0). RISE UP
runs them in PyTorch (``riseup/models/foundation/pat_network.py``) and never
depends on TensorFlow, so this script reads the file with ``h5py``
(``pat.keras_state_dict``) and writes, into the directory given:

- ``model.safetensors`` -- the encoder's weights under ``PatEncoder``'s names;
- ``config.json`` -- the architecture, and where the weights came from (the
  file's name and SHA-256, its Keras version).

That directory is what ``foundation.weights.resolve`` accepts as
``weights_dir=``, and what would be published as a Hugging Face repository
(a maintainer's step, with the CC-BY-4.0 attribution). The H5 file is read as
data, never loaded as a Keras model.

    uv run python scripts/foundation/convert_pat_weights.py PAT-S_29k_weights.h5 checkpoints/pat_small_29k

Refuses to replace an existing checkpoint unless ``OVERWRITE`` is set to True
below or ``--overwrite`` is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

from riseup.models.foundation import pat

#: Set to True to replace a checkpoint already in the output directory.
OVERWRITE = False
#: The files a checkpoint directory holds.
OUTPUTS: tuple[str, ...] = ("model.safetensors", "config.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("h5", type=pathlib.Path, help="a published PAT encoder weights file (.h5)")
    parser.add_argument("out", type=pathlib.Path, help="the checkpoint directory to write")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing checkpoint")
    return parser


def convert(h5: pathlib.Path, out: pathlib.Path, *, overwrite: bool) -> dict:
    """Write ``model.safetensors`` and ``config.json`` for ``h5`` into ``out``; return the config."""
    from safetensors.numpy import save_file

    existing = [out / name for name in OUTPUTS if (out / name).exists()]
    if existing and not (OVERWRITE or overwrite):
        raise SystemExit(f"REFUSING TO OVERWRITE {', '.join(map(str, existing))}: pass --overwrite "
                         "(or set OVERWRITE = True) to replace them.")
    state, config = pat.keras_state_dict(h5)
    digest = hashlib.sha256(h5.read_bytes()).hexdigest()
    config = {
        "model_type": "pat",
        **config,
        "trained_length": pat.TRAINED_LENGTH,
        "source_file": h5.name,
        "source_sha256": digest,
        "source": "https://github.com/njacobsonlab/Pretrained-Actigraphy-Transformer",
        "licence": "CC-BY-4.0",
        "attribution": ("Ruan, Zhang, Oh, Jin and Jacobson, 'A Foundation Model for Wearable Movement "
                        "Data in Mental Health Research', IEEE J Biomed Health Inform, "
                        "doi:10.1109/JBHI.2026.3694809. Converted from Keras to PyTorch by RISE UP."),
    }
    out.mkdir(parents=True, exist_ok=True)
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt", "source_sha256": digest})
    with open(out / "config.json", "w", encoding="utf-8", newline="\n") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")
    return config


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = convert(args.h5, args.out, overwrite=args.overwrite)
    print(f"{args.h5.name}: PAT {config['size']} ({config['num_layers']} layers, patch {config['patch_size']}) "
          f"-> {args.out}")


if __name__ == "__main__":
    main()
