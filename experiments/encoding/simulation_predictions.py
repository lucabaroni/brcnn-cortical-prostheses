"""Matched natural-image predictions for the three LSV1M stimulation checkpoints."""

import os
import numpy as np
import torch
from pathlib import Path
from .models_and_meis import (
    DATA as ARCHIVE,
    SIM_NAMES,
    read,
    get_positions_and_orientations,
    simulation,
)

DATA = Path(os.environ["LSV1M_DATA"])
OUT = Path(os.environ.get("OUTPUT_DIR", "recomputed"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = os.environ.get("PAPER_DEVICE", "cpu")
    raw = np.load(DATA / "all_multi_trial_stims55x55.npy")
    assert raw.shape == (250, 55, 55)
    for name in SIM_NAMES:
        out = OUT / f"simulation_{name}_predictions.npy"
        if out.exists():
            continue
        pred = np.empty((250, 46875), dtype=np.float32)
        if name == "Energy":
            # Reuse the saved common nonlinearity while moving the geometry in blocks.
            model, lo, hi, _ = simulation(name, [0])
            x, y, angle = get_positions_and_orientations(
                ARCHIVE / "simulation_preferences.pkl", list(range(46875))
            )
            images = torch.from_numpy(
                np.load(
                    DATA / "all_multi_trial_stims55x55_preprocessed_centered.npy"
                ).astype("float32")
            )[:, None]
            model.to(device)
            images = images.to(device)
            x, y, angle = x.to(device), y.to(device), angle.to(device)
            with torch.no_grad():
                for start in range(0, 46875, 256):
                    sel = slice(start, start + 256)
                    model.positions_x, model.positions_y, model.orientations = (
                        -y[sel],
                        x[sel],
                        -angle[sel],
                    )
                    pred[:, sel] = model(images).cpu().numpy()
        else:
            model, lo, hi, _ = simulation(name, range(46875))
            model.to(device)
            if name == "BCNN":
                m = read(ARCHIVE / "normalization.json")["simulation"]
                images = (raw - m["image_mean"]) / m["image_std"]
            else:
                images = np.load(
                    DATA / "all_multi_trial_stims55x55_preprocessed_non_centered.npy"
                )
            with torch.no_grad():
                for start in range(0, 250, 4):
                    batch = torch.from_numpy(
                        images[start : start + 4].astype("float32")
                    )[:, None]
                    pred[start : start + len(batch)] = (
                        model(batch.to(device), data_key="all_sessions").cpu().numpy()
                    )
        assert np.isfinite(pred).all()
        np.save(out, pred)
        print("Finished", out, flush=True)
    y = np.load(DATA / "all_multi_trial_resps.npy", mmap_mode="r")
    means = np.empty((250, 46875))
    noise = np.empty_like(means)
    for start in range(0, 250, 2):
        batch = y[start : start + 2]
        means[start : start + len(batch)] = batch.mean(1)
        noise[start : start + len(batch)] = batch.var(1, ddof=1) / 100
    np.savez_compressed(OUT / "simulated_responses.npz", means=means, noise=noise)


if __name__ == "__main__":
    main()
