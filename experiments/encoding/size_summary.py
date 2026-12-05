"""Export the mean and sample SD of the neuron-normalized curves in Figures 2E and 3G."""

import csv
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent


def curves(dataset):
    if dataset == "macaque":
        with h5py.File(HERE / "macaque_size.h5") as h:
            return h["radii"][:], np.stack(
                [g["all_phase_curves"][:, 0].mean(0) for g in h["size_tuning"].values()]
            ).astype(float)
    with np.load(HERE / "simulation_size.npz") as data:
        (disk,) = np.flatnonzero(data["aperture"] == "disk")
        return data["radius_deg"], data["response_above_gray"][:, :, disk].mean(
            1, dtype=float
        )


if __name__ == "__main__":
    with (HERE / "size_tuning.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["dataset", "radius_deg", "neurons", "mean", "sd"])
        for dataset in ["macaque", "simulation"]:
            radii, response = curves(dataset)
            peak = response.max(1)
            keep = np.isfinite(response).all(1) & (peak > 1e-8)
            normalized = response[keep] / peak[keep, None]
            for radius, mean, sd in zip(
                radii, normalized.mean(0), normalized.std(0, ddof=1)
            ):
                writer.writerow([dataset, radius, len(normalized), mean, sd])
