"""Fit the simulated-V1 BRCNN or energy model to source neurons."""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from models import BRCNN_no_scaling, EnergyModel
from .simulation_data import get_LSV1M_dataloaders_preprocessed
from experiments.encoding.models_and_meis import (
    DATA,
    K,
    data_info,
    get_positions_and_orientations,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "fit", choices=["simulation_brcnn", "simulation_energy", "simulation_map_brcnn"]
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("recomputed/training"))
    args = parser.parse_args()
    from nnvision.training.trainers import nnvision_trainer

    torch.cuda.set_device(args.device)
    source = torch.load(K / (args.fit + ".pt"), map_location="cpu")
    settings = json.loads(
        Path(__file__).with_name("simulation_energy.json").read_text()
    )
    trainer = settings["trainer_config"]
    batch_size = settings["dataset_config"]["batch_size"]
    exc, inh = np.arange(20000), np.arange(5000)
    ids = np.r_[exc, inh + 37500]
    x, y, ori = get_positions_and_orientations(DATA / "simulation_preferences.pkl", ids)
    trainer_seed = 0
    energy = args.fit == "simulation_energy"
    if energy:
        trainer_seed = 1
        model = EnergyModel(
            {},
            seed=0,
            **settings["model_config"],
            data_info=data_info(len(ids)),
            positions_x=-y,
            positions_y=x,
            orientations=-ori,
        )
    else:
        if args.fit == "simulation_brcnn":
            cfg = source["config"]
            config = {
                k: v
                for k, v in cfg.items()
                if k in inspect.signature(BRCNN_no_scaling).parameters
            }
            config.update(num_rotations=32, stride=1, use_avg_reg=False)
            batch_size = cfg["batch_size"]
            # Core v8 came from the earlier LSV1M sweep. Its trainer defaults
            # differ from the January fits used for the map-error analysis.
            trainer_seed = cfg.get("seed", 1)
            trainer.update(
                lr_init=cfg["lr_init"],
                fine_tune="core",
                max_iter=1000,
                lr_decay_steps=cfg.get("lr_decay_steps", 3),
                patience=cfg.get("patience", 4),
                adamw=cfg.get("adamW", False),
            )
        else:
            config = dict(source["model_config"])
            trainer = dict(source["trainer_config"])
        config["data_info"] = data_info(len(ids))
        model = BRCNN_no_scaling({}, seed=0, **config)
        model.readout["all_sessions"].mu.data[0, 0, :, 0].copy_(
            torch.stack([x / 5.5, -y / 5.5, ori / np.pi], -1)
        )
    loaders = get_LSV1M_dataloaders_preprocessed(
        exc_neuron_idxs=exc,
        inh_neuron_idxs=inh,
        center_input=args.fit in ("simulation_energy", "simulation_brcnn"),
        batch_size=batch_size,
    )
    trainer["device"] = args.device
    _, _, state = nnvision_trainer(
        model.to(args.device), loaders, seed=trainer_seed, **trainer
    )
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output / (args.fit + ".pt"))


if __name__ == "__main__":
    main()
