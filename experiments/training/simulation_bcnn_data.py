"""Prepare the 95,000/5,000-image source split for BCNN trial 10."""

import pickle
import numpy as np
import torch
from .macaque_data import sha256


def prepare_data(DATA):
    files = [
        DATA / f"all_single_trial_{name}.npy"
        for name in ["stims55x55", "V1_Exc_L23", "V1_Inh_L23"]
    ]
    stimuli, exc, inh = [np.load(p, mmap_mode="r") for p in files]
    assert stimuli.shape == (100000, 55, 55)
    assert exc.shape == (100000, 37500) and inh.shape == (100000, 9375)
    cutoff = len(stimuli) - 5000
    source_ids = np.r_[np.arange(20000), np.arange(5000) + 37500]
    training = validation = np.arange(25000)
    # Copy only the historical source pool; never read transfer-test responses.
    targets = np.empty((len(stimuli), 25000), dtype=np.float32)
    for start in range(0, len(stimuli), 1000):
        end = start + 1000
        targets[start:end, :20000] = exc[start:end, :20000]
        targets[start:end, 20000:] = inh[start:end, :5000]
    if not np.isfinite(targets).all():
        raise ValueError("Nonfinite LSV1M source responses")
    images = np.array(stimuli, dtype=np.float32, copy=True)
    if not np.isfinite(images).all():
        raise ValueError("Nonfinite stimuli")
    image_mean = float(images[:cutoff].mean(dtype=np.float64))
    image_std = float(images[:cutoff].std(dtype=np.float64))
    assert image_std > 0
    images -= image_mean
    images /= image_std
    # Standardize, without extra midpoint centering, as in the newer LSV1M pipeline.
    normalized = np.empty((len(stimuli), len(training)), dtype=np.float32)
    for start in range(0, len(training), 500):
        ids = training[start : start + 500]
        values = targets[:cutoff, ids]
        mean = values.mean(0, dtype=np.float64)
        std = values.std(0, dtype=np.float64)
        std = np.where(std > 1e-8, std, 1.0)
        normalized[:, start : start + len(ids)] = (targets[:, ids] - mean) / std
    pref_path = DATA / "pos_and_ori.pkl"
    with pref_path.open("rb") as handle:
        prefs = pickle.load(handle)
    xy = np.stack(
        [
            np.concatenate(
                [prefs[p]["pos_" + axis] for p in ["V1_Exc_L23", "V1_Inh_L23"]]
            )
            for axis in ["x", "y"]
        ],
        -1,
    )
    xy = xy[source_ids] / np.array([5.5, -5.5])
    assert np.isfinite(xy).all() and np.abs(xy).max() <= 1
    identity = sha256(pref_path) + str(image_mean) + str(image_std)
    data = dict(
        images=torch.from_numpy(images[:, None]),
        targets=torch.from_numpy(targets),
        train_targets=torch.from_numpy(normalized),
        mask=torch.ones(targets.shape, dtype=torch.bool),
        train_rows=torch.arange(cutoff),
        val_rows=torch.arange(cutoff, len(stimuli)),
        train_neurons=torch.from_numpy(training),
        val_neurons=torch.from_numpy(validation),
        preferences=torch.tensor(xy, dtype=torch.float32),
        manifest_sha256=identity,
        training_data_id=identity,
    )
    return data
