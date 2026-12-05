"""Shared trainer, resumable at epoch boundaries, for sweeps and fixed refits."""

import csv
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from .macaque_data import sha256, write_json, training_stats

from experiments.encoding.families import build, regularizer, fixed_geometry


def masked_mse(prediction, target, observed):
    count = observed.sum()
    if count == 0:
        raise ValueError("Training batch has no observed responses.")
    return (prediction[observed] - target[observed]).square().mean()


@torch.no_grad()
def validate(model, data, device, rows=None):
    model.eval()
    rows = data["val_rows"] if rows is None else rows
    neurons = data["val_neurons"]
    output = []
    for batch in rows.split(32):
        output.append(
            model(data["images"][batch].to(device), data_key="all_sessions")[
                :, neurons
            ].cpu()
        )
    prediction = torch.cat(output).double()
    target = data["targets"][rows][:, neurons].double()
    mask = data["mask"][rows][:, neurons]
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite validation predictions.")
    count = mask.sum(0)
    p = (prediction - (prediction * mask).sum(0) / count.clamp_min(1)) * mask
    y = (target - (target * mask).sum(0) / count.clamp_min(1)) * mask
    py = (p * y).sum(0)
    p2, y2 = p.square().sum(0), y.square().sum(0)
    eligible = (count >= 3) & (y2 > 0)
    valid = eligible & (p2 > 0)
    correlations = torch.full((len(neurons),), float("nan"), dtype=torch.float64)
    correlations[valid] = py[valid] / (p2[valid] * y2[valid]).sqrt()
    # Do not improve model selection by silently dropping constant predictions.
    score = (
        correlations[eligible].mean().item()
        if eligible.any() and valid[eligible].all()
        else -1.0
    )
    return score, correlations, count, eligible


def save_torch(path, obj):
    path = Path(path)
    torch.save(obj, str(path) + ".tmp")
    Path(str(path) + ".tmp").replace(path)


def verify_cache(output):
    data = torch.load(output / "data.pt", map_location="cpu")
    if data["manifest_sha256"] != sha256(output / "manifest.json"):
        raise ValueError("Manifest changed since cache preparation.")
    return data


def load_source(source):
    data = verify_cache(source)
    images = data["images"][data["train_rows"]]
    data["energy_input_offset"] = float((images.min() + images.max()) / 2)
    data["training_data_id"] = data["manifest_sha256"]
    return data


def prepare_refit(source, destination):
    data = load_source(source)
    original = json.loads((source / "manifest.json").read_text())
    rows = np.arange(len(data["images"]))
    neurons = np.arange(238)
    mean, std = training_stats(
        data["targets"].numpy(), data["mask"].numpy(), rows, neurons
    )
    image_mean, image_std = data["images"].mean().item(), data["images"].std().item()
    images = (data["images"] - image_mean) / image_std
    raw_stats = original["preprocessing"]
    metadata = {
        "source_manifest_sha256": data["manifest_sha256"],
        "training_partition": "all 238 macaque-1 neurons, all non-test source images",
        "image_ids": original["image_ids"],
        "image_mean": raw_stats["image_mean"] + image_mean * raw_stats["image_std"],
        "image_std": raw_stats["image_std"] * image_std,
        "response_mean": mean.tolist(),
        "response_std": std.tolist(),
        "energy_input_offset": float((images.min() + images.max()) / 2),
        "normalization_method": "affine renormalization of cached images; fit on all source non-test images",
        "target_responses_loaded": False,
    }
    write_json(destination / "refit_data.json", metadata)
    data.update(
        images=images,
        train_rows=torch.arange(len(images)),
        train_neurons=torch.arange(238),
        energy_input_offset=metadata["energy_input_offset"],
        training_data_id=sha256(destination / "refit_data.json"),
    )
    targets = (data["targets"] - torch.from_numpy(mean)) / torch.from_numpy(std)
    targets[~data["mask"]] = 0
    data["train_targets"] = targets
    save_torch(destination / "refit_data.pt", data)
    return data


def train(config, data, directory, device, schedule=None):
    """With a schedule, train fixed epochs without inspecting validation responses."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", config)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = build(config, data, device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["lr_init"], weight_decay=0.0)
    rng = torch.Generator().manual_seed(config["seed"])
    geometry = fixed_geometry(model, config["family"])
    best, best_epoch, bad, reductions, start, elapsed_before = (
        -float("inf"),
        0,
        0,
        0,
        1,
        0.0,
    )
    limit = len(schedule) if schedule is not None else config["max_epochs"]
    if (directory / "last.pt").exists():
        ck = torch.load(directory / "last.pt", map_location="cpu")
        assert (
            ck["config"] == config
            and ck["training_data_id"] == data["training_data_id"]
        )
        assert ck["schedule"] == schedule
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer"])
        rng.set_state(ck["shuffle_rng"])
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"], device=device)
        best, best_epoch, bad, reductions = (
            ck[k] for k in ["best", "best_epoch", "bad", "reductions"]
        )
        start = limit + 1 if ck["stopped"] else ck["epoch"] + 1
        elapsed_before = ck["elapsed_seconds"]
        del ck
    started = time.monotonic()
    indices = data["train_neurons"].to(device)
    for epoch in range(start, limit + 1):
        if schedule is not None:
            for group in optimizer.param_groups:
                group["lr"] = schedule[epoch - 1]
        lr = optimizer.param_groups[0]["lr"]
        tick = time.monotonic()
        model.train()
        ordered = data["train_rows"][
            torch.randperm(len(data["train_rows"]), generator=rng)
        ]
        loss_sum, count_sum = 0.0, 0
        for batch_no, batch in enumerate(ordered.split(config["batch_size"]), 1):
            x = data["images"][batch].to(device)
            y = data["train_targets"][batch].to(device)
            mask = data["mask"][batch][:, data["train_neurons"]].to(device)
            optimizer.zero_grad(set_to_none=True)
            mse = masked_mse(model(x, data_key="all_sessions")[:, indices], y, mask)
            penalty = regularizer(model, config["family"])
            loss = mse + penalty
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite objective")
            loss.backward()
            optimizer.step()
            n = int(mask.sum())
            loss_sum += mse.item() * n
            count_sum += n
            if batch_no % 100 == 0:
                print(
                    f"{config['family']} epoch {epoch} batch {batch_no} mse {mse.item():.5f}",
                    flush=True,
                )
        assert torch.equal(geometry, fixed_geometry(model, config["family"]))
        stop = False
        metrics = {"epoch": epoch, "train/mse": loss_sum / count_sum, "lr": lr}
        compact = {
            "model_state_dict": model.state_dict(),
            "config": config,
            "epoch": epoch,
            "manifest_sha256": data["manifest_sha256"],
            "training_data_id": data["training_data_id"],
        }
        if schedule is None:
            score, corr, counts, eligible = validate(model, data, device)
            if score > best + 1e-6:
                best, best_epoch, bad = score, epoch, 0
                save_torch(directory / "best.pt", dict(compact, val_neuron_corr=score))
                with (directory / "best_validation.csv").open("w") as f:
                    w = csv.writer(f, lineterminator="\n")
                    w.writerow(
                        [
                            "source_neuron_index",
                            "correlation",
                            "observed_images",
                            "target_eligible",
                        ]
                    )
                    w.writerows(
                        (int(i), float(r) if torch.isfinite(r) else "", int(n), bool(e))
                        for i, r, n, e in zip(
                            data["val_neurons"], corr, counts, eligible
                        )
                    )
            else:
                bad += 1
            if bad >= config["patience"]:
                if reductions < config["lr_reductions"]:
                    for group in optimizer.param_groups:
                        group["lr"] *= config["lr_decay_factor"]
                    reductions += 1
                    bad = 0
                else:
                    stop = True
            metrics.update(
                {
                    "val/neuron_corr": score,
                    "val/best_neuron_corr": best,
                    "val/best_epoch": best_epoch,
                    "val/undefined_neurons": int(torch.isnan(corr).sum()),
                }
            )
        else:
            best, best_epoch = 0.0, epoch
            if epoch == limit:
                save_torch(directory / "final.pt", compact)
        metrics.update(
            epoch_seconds=time.monotonic() - tick,
            elapsed_seconds=time.monotonic() - started + elapsed_before,
        )
        with (directory / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")
        save_torch(
            directory / "last.pt",
            dict(
                compact,
                optimizer=optimizer.state_dict(),
                best=best,
                best_epoch=best_epoch,
                bad=bad,
                reductions=reductions,
                shuffle_rng=rng.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device),
                elapsed_seconds=metrics["elapsed_seconds"],
                stopped=stop,
                schedule=schedule,
            ),
        )
        write_json(directory / "status.json", dict(state="running", **metrics))
        print("EPOCH", json.dumps(metrics), flush=True)
        if stop:
            break
    final = directory / ("best.pt" if schedule is None else "final.pt")
    write_json(
        directory / "status.json",
        dict(state="finished", checkpoint_sha256=sha256(final), best_epoch=best_epoch),
    )
