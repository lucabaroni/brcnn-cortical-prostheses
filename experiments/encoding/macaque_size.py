"""Repeat the seed-5 disk-grating measurements at the archived centers and preferences."""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np

from .models_and_meis import K, OUT, macaque
from .stimuli import RADII, dot_centres, full_field, tuning


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remeasure-preferences",
        action="store_true",
        help="Repeat the seed-5 full-field grating search and dot-center fits",
    )
    args = parser.parse_args()
    device = os.environ.get("PAPER_DEVICE", "cpu")
    model, lo, hi, _ = macaque("BRCNN", np.arange(458), K / "macaque_size_seed5.pt")
    model.to(device)
    out = Path(os.environ.get("OUTPUT_DIR", "recomputed/macaque_size"))
    out.mkdir(parents=True, exist_ok=True)
    with (
        h5py.File(OUT / "macaque_size.h5") as source,
        h5py.File(out / "curves.h5", "x") as dest,
    ):
        if args.remeasure_preferences:
            gratings, _ = full_field(model, device, lo, hi)
            centres, _ = dot_centres(model, list(range(458)), device, lo, hi)
        else:
            centres = source["dot_centres"][:]
            gratings = source["preferred_gratings"][:]
        dest["dot_centres"] = centres
        dest["preferred_gratings"] = gratings
        dest["radii"] = RADII
        for n in range(458):
            curves, *_ = tuning(
                model,
                n,
                centres[n],
                gratings[n],
                device,
                lo,
                hi,
            )
            dest.create_dataset(str(n), data=curves[:, 0], compression="gzip")
