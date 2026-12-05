"""Checkpoint-matched encoding models and manuscript MEI examples (CPU)."""

import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import hashlib
import pickle
import re
import ast
import h5py
from models import BRCNN_no_scaling, EnergyModel
from . import stimuli as ex
from .families import build, shared_state

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
K = ROOT / "checkpoints"
DATA = ROOT / "data"
MAC_NAMES = ["BRCNN", "One-layer BRCNN", "Energy", "BCNN"]
SIM_NAMES = ["BRCNN", "Energy", "BCNN"]


def digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def data_info(count):
    return {
        "all_sessions": dict(
            input_dimensions=(1, 1, 55, 55), input_channels=1, output_dimension=count
        )
    }


def load_neuron_preferences(h5_path, num_neurons=458, img_res=None):
    """Load (x, y, orientation) using the position experiment's pixel grid.

    Read img_res from the H5 experiment metadata unless explicitly supplied
    (height, width). Orientation values are radians and are normalized by pi.
    """
    data = {i: {} for i in range(num_neurons)}
    with h5py.File(h5_path, "r") as f:
        if img_res is None:
            arguments = f["preferred_pos"].attrs.get("arguments", "")
            if isinstance(arguments, bytes):
                arguments = arguments.decode("utf-8")
            match = re.search(r"(?:^|/)img_res=(\[[^\]]+\]|\([^\)]+\))", arguments)
            if match is None:
                raise ValueError(
                    "H5 preferred_pos metadata has no img_res; supply it explicitly."
                )
            img_res = ast.literal_eval(match.group(1))
        if len(img_res) != 2 or any(not np.isfinite(v) or v <= 0 for v in img_res):
            raise ValueError("img_res must contain positive finite (height, width).")
        height, width = img_res
        for i in range(num_neurons):
            data[i]["preferred_ori"] = f[f"full_field_params/neuron_{i}"][:][0]
            data[i]["preferred_pos"] = f[f"preferred_pos/neuron_{i}"][:]

    pos1, pos2, ori = [], [], []
    for i in range(num_neurons):
        pos1.append((data[i]["preferred_pos"][0] - (width / 2)) / (width / 2))
        pos2.append((data[i]["preferred_pos"][1] - (height / 2)) / (height / 2))
        ori.append(data[i]["preferred_ori"] / np.pi)

    return map(torch.Tensor, (pos1, pos2, ori))


def get_neuron_indices(neurons_subset):
    """Get excitatory and inhibitory neuron indices based on subset."""
    neuron_ranges = {
        "0": (np.arange(20000), np.arange(5000)),
        "1": (np.arange(20000, 37500), np.arange(5000, 9375)),
        "both": (np.arange(37500), np.arange(9375)),
    }

    if neurons_subset not in neuron_ranges:
        raise ValueError("neurons_subset must be '0', '1', or 'both'")

    return neuron_ranges[neurons_subset]


def get_positions_and_orientations(pos_ori_path, neuron_idxs):
    """Load and process positions and orientations for neurons."""
    with open(pos_ori_path, "rb") as stream:
        pos_ori = pickle.load(stream)

    pos_x = np.concatenate(
        [pos_ori["V1_Exc_L23"]["pos_x"], pos_ori["V1_Inh_L23"]["pos_x"]]
    )
    pos_y = np.concatenate(
        [pos_ori["V1_Exc_L23"]["pos_y"], pos_ori["V1_Inh_L23"]["pos_y"]]
    )
    ori = np.concatenate([pos_ori["V1_Exc_L23"]["ori"], pos_ori["V1_Inh_L23"]["ori"]])

    pos_x = torch.Tensor(pos_x)[neuron_idxs]
    pos_y = torch.Tensor(pos_y)[neuron_idxs]
    ori = torch.Tensor(ori)[neuron_idxs]

    return pos_x, pos_y, ori


def read(path):
    return json.loads(path.read_text())


def macaque(name, ids, override=None):
    paths = [
        K / "macaque_brcnn.pt",
        K / "macaque_one_layer.pt",
        K / "macaque_map_energy_0.pt",
        K / "macaque_bcnn.pt",
    ]
    i = MAC_NAMES.index(name)
    path = override or paths[i]
    normalization = (
        "comparison"
        if override and "map" in override.name
        else ["early", "one", "comparison", "comparison"][i]
    )
    stats = read(DATA / "normalization.json")[normalization]
    prefs = torch.stack(
        list(load_neuron_preferences(DATA / "macaque_preferences.h5")), -1
    )
    saved = torch.load(path, map_location="cpu")
    family = ["brcnn", "brcnn", "energy", "cnn"][i]
    model = build(
        saved["config"],
        dict(preferences=prefs[ids], energy_input_offset=stats["energy_input_offset"]),
        "cpu",
    )
    miss = model.load_state_dict(
        shared_state(saved["model_state_dict"], family), strict=False
    )
    assert not miss.unexpected_keys and all(
        k.startswith(("readout.", "positions_", "orientations", "meshgrid_"))
        for k in miss.missing_keys
    )
    return (
        model.eval().requires_grad_(False),
        -stats["image_mean"] / stats["image_std"],
        (255 - stats["image_mean"]) / stats["image_std"],
        path,
    )


def simulation(name, ids):
    x, y, ang = get_positions_and_orientations(
        DATA / "simulation_preferences.pkl", list(ids)
    )
    prefs = torch.stack([x / 5.5, -y / 5.5, ang / np.pi], -1)
    lo, hi = -1.8347, 2.1465
    if name == "BRCNN":
        path = K / "simulation_brcnn.pt"
        saved = torch.load(path, map_location="cpu")
        cfg = {
            k: v
            for k, v in saved["config"].items()
            if k in inspect.signature(BRCNN_no_scaling).parameters
        }
        cfg.update(
            num_rotations=32,
            stride=1,
            input_regularizer="LaplaceL2norm",
            input_kern=cfg.get("input_kern", 3),
            upsampling=cfg.get("upsampling", 1),
            use_avg_reg=False,
            data_info=data_info(len(ids)),
        )
        model = BRCNN_no_scaling({}, seed=0, **cfg)
        miss = model.load_state_dict(saved["core_state_dict"], strict=False)
        assert not miss.unexpected_keys and all(
            k.startswith("readout.") for k in miss.missing_keys
        )
        model.readout["all_sessions"].mu.data[0, 0, :, 0].copy_(prefs)
    elif name == "Energy":
        path = K / "simulation_energy.pt"
        saved = torch.load(path, map_location="cpu")
        cfg = dict(
            saved["model_config"],
            positions_x=-y,
            positions_y=x,
            orientations=-ang,
            data_info=data_info(len(ids)),
        )
        model = EnergyModel({}, seed=0, **cfg)
        skip = (
            "positions_x",
            "positions_y",
            "orientations",
            "meshgrid_x",
            "meshgrid_y",
        )
        miss = model.load_state_dict(
            {k: v for k, v in saved["model_state_dict"].items() if k not in skip},
            strict=False,
        )
        assert set(miss.missing_keys) == set(skip) and not miss.unexpected_keys
        lo, hi = -(hi - lo) / 2, (hi - lo) / 2
    else:
        path = K / "simulation_bcnn.pt"
        saved = torch.load(path, map_location="cpu")
        model = build(saved["config"], dict(preferences=prefs[:, :2]), "cpu")
        miss = model.load_state_dict(
            shared_state(saved["model_state_dict"], "cnn"), strict=False
        )
        assert miss.missing_keys == ["readout.positions"] and not miss.unexpected_keys
        manifest = read(DATA / "normalization.json")["simulation"]
        lo = -manifest["image_mean"] / manifest["image_std"]
        hi = (100 - manifest["image_mean"]) / manifest["image_std"]
    return model.eval().requires_grad_(False), lo, hi, path


def main():
    dataset = sys.argv[1]
    names, loader, ids, res = (
        (MAC_NAMES, macaque, [0, 72, 79], 46)
        if dataset == "macaque"
        else (SIM_NAMES, simulation, [0, 1, 2], 55)
    )
    ex.RES = res
    torch.set_num_threads(2)
    device = os.environ.get("PAPER_DEVICE", "cpu")
    for name in sys.argv[2:] or names:
        model, lo, hi, path = loader(name, ids)
        output = Path(os.environ.get("OUTPUT_DIR", "recomputed/meis"))
        output.mkdir(parents=True, exist_ok=True)
        dest = output / f"{dataset}_{name}_meis.npz"
        checkpoint_sha256 = digest(path)
        if dest.exists() and np.load(dest)["sha256"] == checkpoint_sha256:
            continue
        images, acts, trace = ex.optimize_meis(
            model.to(device), range(len(ids)), device, lo, hi
        )
        temp = dest.with_suffix(f".{os.getpid()}.npz")
        np.savez(
            temp,
            images=images,
            activations=acts,
            trace=trace,
            ids=ids,
            limits=[lo, hi],
            checkpoint=str(path),
            sha256=checkpoint_sha256,
        )
        temp.replace(dest)
        print("Finished", dataset, name, flush=True)


if __name__ == "__main__":
    main()
