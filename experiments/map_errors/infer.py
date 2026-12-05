"""Inference-only position/orientation robustness, with shared BRCNN features.

Run from the repository root with the orientation_aware_protocol_env interpreter.
No training or checkpoint mutation. See --help for smoke and full-run options.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F

POSITION = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0]
ORIENTATION = [0.0, 5.0, 15.0, 30.0, 45.0, 60.0, 90.0]
from experiments.encoding.models_and_meis import (
    K,
    DATA,
    macaque,
    simulation,
    get_positions_and_orientations,
    data_info,
)
from experiments.encoding.macaque_predictions import images_for_subject


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def configurations(repeats):
    rows = [
        dict(
            noise="baseline",
            condition="baseline",
            level=0,
            realization=-1,
            position_deg=0.0,
            orientation_deg=0.0,
        )
    ]
    for noise in ["fixed", "gaussian"]:
        for condition in ["position", "orientation", "combined"]:
            for level in range(1, len(POSITION)):
                for realization in range(repeats):
                    rows.append(
                        dict(
                            noise=noise,
                            condition=condition,
                            level=level,
                            realization=realization,
                            position_deg=POSITION[level]
                            if condition != "orientation"
                            else 0.0,
                            orientation_deg=ORIENTATION[level]
                            if condition != "position"
                            else 0.0,
                        )
                    )
    return rows


def noise_draws(n, repeats, seed):
    """Independent draws per neuron, reproducibly shared by models and levels."""
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, (repeats, n))
    fixed = np.stack(
        [np.cos(phi), np.sin(phi), rng.choice([-1.0, 1.0], (repeats, n))], axis=-1
    )
    gaussian = rng.standard_normal((repeats, n, 3))
    gaussian[..., :2] /= np.sqrt(2)  # radial RMS = 1, not per-axis SD = 1
    return {"fixed": fixed.astype("float32"), "gaussian": gaussian.astype("float32")}


def deltas(rows, draws, start, stop, device):
    result = np.zeros((len(rows), stop - start, 3), dtype="float32")
    for i, row in enumerate(rows):
        if row["noise"] != "baseline":
            result[i] = draws[row["noise"]][row["realization"], start:stop]
            result[i] *= [
                row["position_deg"],
                row["position_deg"],
                row["orientation_deg"],
            ]
    return torch.from_numpy(result).to(device)


def perturbed_geometry(model, family, delta, start, stop, half_extent):
    """Common axes: image-horizontal x, image-vertical y, positive preference angle.

    Energy's historical meshgrid stores row coordinate in positions_x, column
    coordinate in positions_y; its orientation has the opposite sign.
    Preserve the fitted baseline (including historical coordinate conventions).
    """
    if family == "brcnn":
        base = model.readout["all_sessions"].mu[0, 0, start:stop, 0].detach()
        geometry = base[None].expand(len(delta), -1, -1).clone()
        geometry[..., :2] += delta[..., :2] / half_extent
        geometry[..., 2] += delta[..., 2] / 180.0
        outside = (geometry[..., :2].abs() > 1).any(-1)
    else:
        base = torch.stack(
            [
                model.positions_x[start:stop],
                model.positions_y[start:stop],
                model.orientations[start:stop],
            ],
            -1,
        ).detach()
        geometry = base[None].expand(len(delta), -1, -1).clone()
        geometry[..., 0] += delta[..., 1]
        geometry[..., 1] += delta[..., 0]
        geometry[..., 2] -= torch.deg2rad(delta[..., 2])
        outside = (geometry[..., :2].abs() > half_extent).any(-1)
    return geometry, outside


def sample_features(features, geometry, bias=None):
    """features: B,1,R+1,H,W; geometry: configurations,neurons,3."""
    grid = geometry.clone()
    grid[..., :2].clamp_(-1, 1)
    grid[..., 2] = (grid[..., 2] + 1).remainder(2) - 1
    grid = grid[None, :, :, None, :].expand(len(features), -1, -1, -1, -1)
    prediction = F.grid_sample(
        features, grid, align_corners=True, padding_mode="border", mode="bilinear"
    )[:, 0, :, :, 0]
    if bias is not None:
        prediction = prediction + bias
    return prediction.permute(1, 0, 2)  # configuration, image, neuron


def filter_bank(model, geometry):
    """Build original even/odd filters once for a bounded configuration/neuron block."""
    px, py, ori = geometry.unbind(-1)
    x, y = model.meshgrid_x[0], model.meshgrid_y[0]
    cos, sin = ori.cos()[..., None, None], ori.sin()[..., None, None]
    xr, yr = x * cos - y * sin, x * sin + y * cos
    prx = ori.cos() * px - ori.sin() * py
    pry = ori.sin() * px + ori.cos() * py
    envelope = torch.exp(
        -0.5
        * (
            (xr - prx[..., None, None]).square() / (model.sigma_x.square() + 0.000005)
            + (yr - pry[..., None, None]).square() / (model.sigma_y.square() + 0.000005)
        )
    )
    phase = 2 * np.pi * model.f * (xr + prx[..., None, None])
    return (model.filter_scale * envelope * phase.cos()).flatten(-2), (
        model.filter_scale * envelope * (phase + np.pi / 2).cos()
    ).flatten(-2)


def energy_predictions(model, images, filters, start, stop):
    even, odd = filters
    x = (images - getattr(model, "input_offset", 0.0)).sum(1).flatten(1)
    a, b = x @ even.transpose(-1, -2), x @ odd.transpose(-1, -2)
    energy = a.square() + b.square()
    if model.nonlinearity_name == "piecewise_nonlinearity":
        energy = energy - model.filter_bias
    pred = model.nonlinearity(energy.reshape(-1, 1)).reshape(energy.shape)
    scale, bias = model.final_scale, model.final_bias
    if scale.numel() > 1:
        scale = scale[..., start:stop]
    if bias.numel() > 1:
        bias = bias[..., start:stop]
    return pred * scale + bias


def pearson(prediction, target):
    """Two-pass, float64 masked Pearson; undefined predictions remain NaN."""
    assert torch.isfinite(prediction).all(), "Nonfinite prediction"
    x, y = prediction.double(), target.double()[None]
    valid = torch.isfinite(y)
    count = valid.sum(1, keepdim=True)
    y = torch.where(valid, y, 0)
    x = torch.where(valid, x, 0)
    xc = torch.where(valid, x - x.sum(1, keepdim=True) / count.clamp_min(1), 0)
    yc = torch.where(valid, y - y.sum(1, keepdim=True) / count.clamp_min(1), 0)
    den = (xc.square().sum(1) * yc.square().sum(1)).sqrt()
    result = (xc * yc).sum(1) / den
    return torch.where((count[:, 0] >= 3) & (den > 0), result, torch.nan)


def load_dataset(name):
    if name == "macaque":
        images, ids, image_ids = images_for_subject(30, "comparison")
        means = np.load(DATA / "macaque_30.npz")["means"]
        data = dict(
            neuron_ids=ids.tolist(),
            means=means,
            image_ids=image_ids,
            half_extent=1.335,
            inputs={"brcnn": images, "energy": images},
        )
    else:
        ids = np.r_[20000:37500, 42500:46875]
        with np.load(DATA / "simulated_responses.npz") as z:
            means = z["means"][:, ids]
        data = dict(
            neuron_ids=ids.tolist(),
            means=means,
            image_ids=np.arange(len(means)),
            half_extent=5.5,
            inputs={},
        )
        for family, suffix in [("brcnn", "non_centered"), ("energy", "centered")]:
            path = (
                Path(os.environ["LSV1M_DATA"])
                / f"all_multi_trial_stims55x55_preprocessed_{suffix}.npy"
            )
            data["inputs"][family] = torch.from_numpy(np.load(path)).unsqueeze(1)
    valid_targets = np.isfinite(data["means"]).sum(0) >= 3
    valid_targets &= np.nanstd(data["means"], axis=0) > 0
    assert valid_targets.all(), (
        "Fix population using response eligibility before evaluating perturbations"
    )
    return data


def load_model(dataset, family, seed, data, device):
    ids = data["neuron_ids"]
    if dataset == "macaque":
        path = K / f"macaque_map_{family}_{seed}.pt"
        model = macaque("BRCNN" if family == "brcnn" else "Energy", ids, path)[0]
    elif family == "energy":
        model, _, _, path = simulation("Energy", ids)
    else:
        from models import BRCNN_no_scaling

        path = K / "simulation_map_brcnn.pt"
        saved = torch.load(path, map_location="cpu")
        config = dict(saved["model_config"], data_info=data_info(len(ids)))
        model = BRCNN_no_scaling({}, seed=0, **config)
        model.core.load_state_dict(
            {
                k[5:]: v
                for k, v in saved["model_state_dict"].items()
                if k.startswith("core.")
            }
        )
        x, y, angle = get_positions_and_orientations(
            DATA / "simulation_preferences.pkl", ids
        )
        model.readout["all_sessions"].mu.data[0, 0, :, 0].copy_(
            torch.stack([x / 5.5, -y / 5.5, angle / np.pi], -1)
        )
    return model.eval().requires_grad_(False).to(device), dict(
        path=str(path), sha256=sha256(path)
    )


@torch.inference_mode()
def validate(model, family, images, half_extent):
    """Compare fast predictions to actual ordinary forwards, including boundaries."""
    images = images[:4]
    n = min(
        5,
        model.readout["all_sessions"].outdims
        if family == "brcnn"
        else model.num_neurons,
    )
    if family == "brcnn":
        readout = model.readout["all_sessions"]
        saved = readout.mu.clone()
        raw = model.core(images)
        features = torch.cat([raw, raw[:, :1]], 1).unsqueeze(1)
    else:
        saved = torch.stack(
            [model.positions_x, model.positions_y, model.orientations], -1
        ).clone()
    reports = []
    try:
        for dx, dy, angle in [
            (0.0, 0.0, 0.0),
            (0.1, -0.25, 15.0),
            (2.0, 2.0, -90.0),
            (8.0, -8.0, 215.0),
        ]:
            delta = images.new_tensor([dx, dy, angle])[None, None].expand(1, n, 3)
            geometry, _ = perturbed_geometry(model, family, delta, 0, n, half_extent)
            if family == "brcnn":
                fast = sample_features(
                    features,
                    geometry,
                    None if readout.bias is None else readout.bias[:n],
                )[0]
                readout.mu[0, 0, :n, 0] = geometry[0]
            else:
                fast = energy_predictions(
                    model, images, filter_bank(model, geometry), 0, n
                )[0]
                model.positions_x[:n], model.positions_y[:n], model.orientations[:n] = (
                    geometry[0].unbind(-1)
                )
            ordinary = model(images, data_key="all_sessions")[:, :n]
            torch.testing.assert_close(fast, ordinary, rtol=3e-4, atol=3e-5)
            reports.append(
                dict(
                    error=[dx, dy, angle],
                    max_absolute_error=float((fast - ordinary).abs().max()),
                )
            )
            if family == "brcnn":
                readout.mu.copy_(saved)
            else:
                model.positions_x.copy_(saved[:, 0])
                model.positions_y.copy_(saved[:, 1])
                model.orientations.copy_(saved[:, 2])
        baseline = model(images, data_key="all_sessions")[:, :n]
        if family == "brcnn":
            readout.mu[..., 2] += 1.0
        else:
            model.orientations -= np.pi
        opposite = model(images, data_key="all_sessions")[:, :n]
        reports.append(
            dict(
                shift_180_mean_absolute_change=float(
                    (baseline - opposite).abs().mean()
                ),
                shift_180_max_absolute_change=float((baseline - opposite).abs().max()),
            )
        )
    finally:
        if family == "brcnn":
            readout.mu.copy_(saved)
        else:
            model.positions_x.copy_(saved[:, 0])
            model.positions_y.copy_(saved[:, 1])
            model.orientations.copy_(saved[:, 2])
    return reports


@torch.inference_mode()
def evaluate(model, family, data, rows, draws, args, destination, checkpoint):
    device = args.device
    images = data["inputs"][family].to(device)
    validation = validate(model, family, images, data["half_extent"])
    write_json(destination.with_suffix(".validation.json"), validation)
    n = len(data["neuron_ids"])
    targets = torch.as_tensor(data["means"], device=device)
    # Cache small final feature maps on device, never all intermediate activations.
    if family == "brcnn":
        features = torch.cat(
            [model.core(batch) for batch in images.split(args.image_batch)]
        )
        features = torch.cat([features, features[:, :1]], 1).unsqueeze(1)
        print("Cached final BRCNN features", tuple(features.shape), flush=True)
    correlations = np.empty((len(rows), n), dtype="float32")
    outside = np.zeros(len(rows), dtype="float64")
    baseline_prediction = np.empty((len(images), n), dtype="float32")
    started = time.monotonic()
    last_log = started
    for c in range(0, len(rows), args.config_batch):
        block = rows[c : c + args.config_batch]
        for start in range(0, n, args.neuron_batch):
            stop = min(n, start + args.neuron_batch)
            delta = deltas(block, draws, start, stop, device)
            geometry, out = perturbed_geometry(
                model,
                family,
                delta,
                start,
                stop,
                data["half_extent"],
            )
            outside[c : c + len(block)] += out.sum(-1).cpu().numpy() / n
            if family == "brcnn":
                readout = model.readout["all_sessions"]
                bias = None if readout.bias is None else readout.bias[start:stop]
                pred = sample_features(features, geometry, bias)
            else:
                pred = energy_predictions(
                    model, images, filter_bank(model, geometry), start, stop
                )
            correlations[c : c + len(block), start:stop] = (
                pearson(pred, targets[:, start:stop]).cpu().numpy()
            )
            if c == 0:
                baseline_prediction[:, start:stop] = pred[0].cpu().numpy()
        if c == 0:
            assert np.isfinite(correlations[0]).all(), "Undefined baseline correlation"
            with np.load(Path(__file__).parent / destination.name) as reference:
                np.testing.assert_allclose(
                    correlations[0], reference["correlations"][0], rtol=3e-4, atol=3e-5
                )
            print(
                "Baseline verified",
                destination.name,
                float(correlations[0].mean()),
                flush=True,
            )
        now = time.monotonic()
        if now - last_log > 20 or c + len(block) == len(rows):
            print(
                destination.name,
                f"{c + len(block)}/{len(rows)} configurations; {now - started:.1f}s",
                flush=True,
            )
            write_json(
                destination.with_suffix(".progress.json"),
                dict(
                    completed=c + len(block),
                    total=len(rows),
                    elapsed_seconds=now - started,
                ),
            )
            last_log = now
    # Undefined correlation at strong perturbations is retained, never silently dropped.
    np.savez_compressed(
        destination,
        correlations=correlations,
        outside_fraction=outside,
        baseline_prediction=baseline_prediction,
        neuron_ids=data["neuron_ids"],
        image_ids=data["image_ids"],
    )
    write_json(
        destination.with_suffix(".metadata.json"),
        dict(
            checkpoint=checkpoint,
            baseline_mean_r=float(correlations[0].mean()),
            undefined_correlations=int(np.isnan(correlations).sum()),
            elapsed_seconds=time.monotonic() - started,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            dataset=args.dataset_current,
            family=family,
            training_seed=args.seed_current,
        ),
    )
    print("Saved", destination, "baseline r", float(correlations[0].mean()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["macaque", "lsv1m"],
        default=["macaque", "lsv1m"],
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--realizations", type=int, default=20)
    parser.add_argument("--random-seed", type=int, default=20261109)
    parser.add_argument("--image-batch", type=int, default=8)
    parser.add_argument("--config-batch", type=int, default=4)
    parser.add_argument("--neuron-batch", type=int, default=512)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Validate real model forwards and exit without full curves",
    )
    args = parser.parse_args()
    assert (
        min(args.realizations, args.image_batch, args.config_batch, args.neuron_batch)
        > 0
    )
    args.output.mkdir(parents=True, exist_ok=True)
    # Refuse accidental overwrite; a rerun goes to a new explicit directory.
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Use a new output directory: {manifest_path}")
    torch.set_num_threads(2)
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows = configurations(args.realizations)
    manifest = dict(
        arguments={
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        position_deg=POSITION,
        orientation_deg=ORIENTATION,
        configurations=rows,
        source_sha256=sha256(__file__),
        pid=os.getpid(),
        dependencies=dict(torch=torch.__version__, numpy=np.__version__),
        spatial_extent_deg=dict(macaque=2.67, lsv1m=11.0),
        metric="Mean per-neuron Pearson r across images after trial averaging; seeds averaged at r level",
        band="2.5–97.5 percentiles across perturbation realizations, not a confidence interval",
        boundary="Unclipped requested coordinates; native BRCNN clamping/border sampling and energy filter truncation",
        angular_mode="native",
        gaussian="Position radial RMS d; per-axis SD d/sqrt(2). Orientation unwrapped SD alpha.",
        model_selection="Macaque three original comparison BRCNN refits and three updated monotonic energy refits; LSV1M loader checkpoints, held-out neurons",
    )
    write_json(manifest_path, manifest)
    import shutil

    shutil.copy2(__file__, args.output / "robustness_source.py")
    try:
        for dataset in args.datasets:
            print("Loading", dataset, flush=True)
            data = load_dataset(dataset)
            write_json(
                args.output / f"{dataset}_data.json",
                dict(
                    neurons=len(data["neuron_ids"]),
                    images=len(data["image_ids"]),
                    half_extent=data["half_extent"],
                    neuron_ids=data["neuron_ids"],
                ),
            )
            draws = noise_draws(
                len(data["neuron_ids"]), args.realizations, args.random_seed
            )
            np.savez_compressed(args.output / f"{dataset}_noise.npz", **draws)
            for family in ["brcnn", "energy"]:
                for seed in [0] if args.smoke or dataset == "lsv1m" else [0, 1, 2]:
                    args.dataset_current, args.seed_current = dataset, seed
                    print("Loading model", dataset, family, seed, flush=True)
                    model, checkpoint = load_model(
                        dataset, family, seed, data, args.device
                    )
                    torch.cuda.reset_peak_memory_stats()
                    destination = args.output / f"{dataset}_{family}_seed_{seed}.npz"
                    if args.smoke:
                        report = validate(
                            model,
                            family,
                            data["inputs"][family][:4].to(args.device),
                            data["half_extent"],
                        )
                        write_json(destination.with_suffix(".validation.json"), report)
                        print("PASS", dataset, family, report, flush=True)
                    else:
                        evaluate(
                            model,
                            family,
                            data,
                            rows,
                            draws,
                            args,
                            destination,
                            checkpoint,
                        )
                    del model
                    torch.cuda.empty_cache()
            del data, draws
        write_json(
            args.output / "status.json", dict(state="finished", smoke=args.smoke)
        )
    except Exception:
        write_json(
            args.output / "status.json",
            dict(state="failed", traceback=traceback.format_exc()),
        )
        raise


if __name__ == "__main__":
    main()
