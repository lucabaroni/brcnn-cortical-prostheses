"""Repeat the seed-5 disk-grating measurements at the archived centers and preferences."""

import os
from pathlib import Path

import h5py
import numpy as np

from .models_and_meis import K, OUT, macaque
from .stimuli import RADII, tuning


if __name__ == "__main__":
    device = os.environ.get("PAPER_DEVICE", "cpu")
    model, lo, hi, _ = macaque("BRCNN", np.arange(458), K / "macaque_size_seed5.pt")
    model.to(device)
    out = Path(os.environ.get("OUTPUT_DIR", "recomputed/macaque_size"))
    out.mkdir(parents=True, exist_ok=True)
    with (
        h5py.File(OUT / "macaque_size.h5") as source,
        h5py.File(out / "curves.h5", "x") as dest,
    ):
        dest["radii"] = RADII
        for n in range(458):
            curves, *_ = tuning(
                model,
                n,
                source["dot_centres"][n],
                source["preferred_gratings"][n],
                device,
                lo,
                hi,
            )
            dest.create_dataset(str(n), data=curves[:, 0], compression="gzip")
