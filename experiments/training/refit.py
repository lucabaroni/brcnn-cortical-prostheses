"""Refit one of the model configurations used in the paper."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .macaque_data import prepare, training_stats, sha256, write_json
from .trainer import prepare_refit, train, verify_cache
from experiments.encoding.models_and_meis import K


def image_validation_data(source, output):
    data = verify_cache(source)
    old = json.loads((source / "manifest.json").read_text())
    ids = np.array(old["image_ids"])
    perm = np.random.default_rng(1000).permutation(len(ids))
    cut = int(0.8 * len(ids))
    tr = np.sort(perm[:cut])
    va = np.sort(perm[cut:])
    neurons = np.arange(238)
    assert not set(ids[tr]) & set(ids[va])
    assert not set(ids) & set(old["reserved_test_image_ids"])
    assert (
        len(np.unique(ids)) == len(ids)
        and data["mask"][tr].any(1).all()
        and data["mask"][va].any(1).all()
    )
    mean, std = training_stats(
        data["targets"].numpy(), data["mask"].numpy(), tr, neurons
    )
    # Affine renormalization of cached images is equivalent to fitting raw-image moments.
    im_mean = data["images"][tr].mean().item()
    im_std = data["images"][tr].std().item()
    images = (data["images"] - im_mean) / im_std
    y = (data["targets"] - torch.from_numpy(mean)) / torch.from_numpy(std)
    y[~data["mask"]] = 0
    counts = data["mask"][va].sum(0)
    assert (counts >= 3).all()
    rawstats = old["preprocessing"]
    stats = dict(
        training_partition="all238 macaque1 neurons;80% non-test image IDs for training,20% held out for stopping",
        source_manifest_sha256=sha256(source / "manifest.json"),
        image_ids=ids.tolist(),
        train_image_ids=ids[tr].tolist(),
        validation_image_ids=ids[va].tolist(),
        image_split_seed=1000,
        image_mean=rawstats["image_mean"] + im_mean * rawstats["image_std"],
        image_std=im_std * rawstats["image_std"],
        response_mean=mean.tolist(),
        response_std=std.tolist(),
        energy_input_offset=float((images[tr].min() + images[tr].max()) / 2),
        normalization_method="fit only training images and observed training-image responses; ddof0 response std; cached-image affine transformation",
        target_responses_loaded=False,
    )
    write_json(output / "refit_data.json", stats)
    data.update(
        images=images,
        train_targets=y,
        train_rows=torch.from_numpy(tr),
        val_rows=torch.from_numpy(va),
        train_neurons=torch.arange(238),
        val_neurons=torch.arange(238),
        energy_input_offset=stats["energy_input_offset"],
        training_data_id=sha256(output / "refit_data.json"),
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    recipes = json.loads(Path(__file__).with_name("recipes.json").read_text())
    parser.add_argument("fit", choices=sorted(recipes))
    parser.add_argument("--output", type=Path, default=Path("recomputed/training"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, choices=range(10), help="Initialization for a macaque_brcnn refit")
    args = parser.parse_args()
    if args.seed is not None and args.fit != "macaque_brcnn":
        parser.error("--seed applies to macaque_brcnn")
    torch.cuda.set_device(args.device)
    recipe = recipes[args.fit]
    destination = args.output / args.fit
    if args.seed is not None:
        destination = destination / f"seed_{args.seed}"
    destination.mkdir(parents=True, exist_ok=True)
    if args.fit == "simulation_bcnn":
        from .simulation_bcnn_data import prepare_data

        data = prepare_data(Path(os.environ["LSV1M_DATA"]))
    else:
        source = args.output / "macaque_source"
        if not (source / "data.pt").exists():
            prepare(source, Path(os.environ["MACAQUE_DATA"]))
        data = (
            image_validation_data(source, destination)
            if recipe["schedule"] is None
            else prepare_refit(source, destination)
        )
    config = torch.load(K / (args.fit + ".pt"), map_location="cpu")["config"]
    if args.seed is not None:
        config["seed"] = args.seed
    train(config, data, destination, args.device, schedule=recipe["schedule"])


if __name__ == "__main__":
    main()
