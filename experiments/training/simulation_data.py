import os
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from collections import namedtuple


class LSV1M_Dataset(Dataset):
    def __init__(self, resps, stims, neuron_idxs=None, names=("inputs", "targets")):
        super().__init__()

        self.stims = torch.Tensor(stims).unsqueeze(1)
        self.resps = torch.Tensor(resps)
        self.DataPoint = namedtuple("DataPoint", names)

    def __len__(self):
        return len(self.stims)

    def __getitem__(self, index):
        tensors_expanded = [self.stims[index], self.resps[index]]
        return self.DataPoint(*tensors_expanded)


def get_LSV1M_dataloaders_preprocessed(
    population="both",
    n_images_val=5000,
    exc_neuron_idxs=np.arange(0, 37500),
    inh_neuron_idxs=np.arange(0, 9375),
    normalize_input=True,
    center_input=True,
    normalize_target=True,
    batch_size=16,
):

    assert normalize_input == True, (
        "Normalization of input is required for preprocessed data"
    )
    assert normalize_target == True, (
        "Normalization of target is required for preprocessed data"
    )
    if population == "both":
        neuron_idxs = list(exc_neuron_idxs) + list(inh_neuron_idxs + 37500)
        resps = [
            Path(os.environ["LSV1M_DATA"])
            / "all_single_trial_V1_Exc_L23_preprocessed.npy",
            Path(os.environ["LSV1M_DATA"])
            / "all_single_trial_V1_Inh_L23_preprocessed.npy",
        ]
    if population == "exc":
        neuron_idxs = list(exc_neuron_idxs)
        resps = [
            Path(os.environ["LSV1M_DATA"])
            / "all_single_trial_V1_Exc_L23_preprocessed.npy"
        ]
    if population == "inh":
        neuron_idxs = list(inh_neuron_idxs)
        resps = [
            Path(os.environ["LSV1M_DATA"])
            / "all_single_trial_V1_Inh_L23_preprocessed.npy"
        ]

    print("loading data")
    resps = np.concatenate([np.load(resp) for resp in resps], -1)
    if center_input:
        stims = np.load(
            Path(os.environ["LSV1M_DATA"])
            / "all_single_trial_stims55x55_preprocessed_centered.npy"
        )
    else:
        stims = np.load(
            Path(os.environ["LSV1M_DATA"])
            / "all_single_trial_stims55x55_preprocessed_non_centered.npy"
        )
    ds_train = LSV1M_Dataset(
        resps=resps[:-n_images_val, neuron_idxs], stims=stims[:-n_images_val]
    )
    ds_validation = LSV1M_Dataset(
        resps=resps[-n_images_val:, neuron_idxs], stims=stims[-n_images_val:]
    )
    dataloaders = {
        "train": {
            "all_sessions": DataLoader(ds_train, batch_size=batch_size, shuffle=True)
        },
        "validation": {
            "all_sessions": DataLoader(
                ds_validation, batch_size=batch_size, shuffle=False
            )
        },
    }
    print("loading test data")
    resps_multi = np.load(
        Path(os.environ["LSV1M_DATA"]) / "all_multi_trial_resps_preprocessed.npy"
    )
    if center_input:
        stims_multi = np.load(
            Path(os.environ["LSV1M_DATA"])
            / "all_multi_trial_stims55x55_preprocessed_centered.npy"
        )
    else:
        stims_multi = np.load(
            Path(os.environ["LSV1M_DATA"])
            / "all_multi_trial_stims55x55_preprocessed_non_centered.npy"
        )

    ds_test = LSV1M_Dataset(
        resps=resps_multi.mean(axis=1)[:, neuron_idxs], stims=stims_multi
    )
    dataloaders["test"] = {
        "all_sessions": DataLoader(ds_test, batch_size=16, shuffle=True, num_workers=0)
    }
    return dataloaders
