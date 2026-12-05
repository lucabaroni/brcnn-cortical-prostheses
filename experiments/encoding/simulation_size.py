"""Measure the disk-grating responses of 100 held-out simulated V1 neurons."""

from pathlib import Path
import csv
import itertools
import inspect
from models import BRCNN_no_scaling
import os
import json
from .models_and_meis import (
    K,
    DATA,
    digest as sha256,
    data_info,
    get_positions_and_orientations,
    get_neuron_indices,
)

BRCNN_CHECKPOINT = K / "simulation_brcnn.pt"
import numpy as np
import torch
import torch.nn.functional as F


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))


out = Path(os.environ.get("OUTPUT_DIR", "recomputed/simulation_size"))
out.mkdir(parents=True, exist_ok=True)
device = os.environ.get("PAPER_DEVICE", "cuda:0")
torch.set_num_threads(2)
torch.set_grad_enabled(False)
rng = np.random.default_rng(0)
exc, inh = get_neuron_indices("1")
ids = np.r_[
    np.sort(rng.choice(exc, 80, replace=False)),
    37500 + np.sort(rng.choice(inh, 20, replace=False)),
]
labels = np.where(ids < 37500, "exc", "inh")
source = DATA / "simulation_preferences.pkl"
px, py, ori = get_positions_and_orientations(str(source), ids)
pref = torch.stack([px / 5.5, -py / 5.5, ori / np.pi], -1)
saved = torch.load(BRCNN_CHECKPOINT, map_location="cpu")
config = {
    k: v
    for k, v in saved["config"].items()
    if k in inspect.signature(BRCNN_no_scaling).parameters
}
config.update(
    num_rotations=32, stride=1, use_avg_reg=False, data_info=data_info(len(ids))
)
model = BRCNN_no_scaling({}, seed=0, **config)
weights = {
    k[len("core.") :]: v
    for k, v in saved["core_state_dict"].items()
    if k.startswith("core.")
}
model.core.load_state_dict(weights, strict=True)
model.readout["all_sessions"].mu[0, 0, :, 0].copy_(pref)
model.to(device).eval().requires_grad_(False)
ckpt = dict(path=str(BRCNN_CHECKPOINT), sha256=sha256(BRCNN_CHECKPOINT))
readout = model.readout["all_sessions"]
grid = readout.grid.detach().clone()
assert readout.bias is None

# Materialize rotated filters once and fold inference batch normalization.
layers = []
for stage in model.core.features:
    conv = stage.hermite_conv
    w = conv.weights_all_rotations
    bn = stage.norm.batch_norm
    gain = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    offset = bn.bias - gain * bn.running_mean
    gain, offset = gain.repeat(32), offset.repeat(32)
    layers.append(
        (
            (w * gain[:, None, None, None])
            .half()
            .contiguous(memory_format=torch.channels_last),
            offset.half(),
            stage.nonlin,
            w.shape[-1] // 2,
        )
    )
margin = sum(layer[-1] for layer in layers)
crop = 2 * margin + 2


def predict(images, geometry):
    x = (
        torch.as_tensor(images, device=device)
        .half()
        .contiguous(memory_format=torch.channels_last)
    )
    for w, bias, activation, padding in layers:
        x = activation(F.conv2d(x, w, bias, padding=padding))
    x = torch.cat([x, x[:, :1]], 1).unsqueeze(1).float()
    return (
        F.grid_sample(
            x,
            geometry.expand(len(x), -1, -1, -1, -1),
            align_corners=True,
            padding_mode="border",
        )
        .reshape(len(x), -1)
        .cpu()
        .numpy()
    )


angle = np.arange(36) * np.pi / 36
freq = np.linspace(0.5, 1.5, 11)
phase = np.arange(36) * np.pi / 18
radius = np.linspace(0, 5.5, 40)
axis = (np.arange(55) - 27) * 0.2
X, Y = np.meshgrid(axis, -axis)
gray = (-1.8347 + 2.1465) / 2
amplitude = (2.1465 + 1.8347) / 2


def wave(x, y, a, f, p):
    return np.sin(2 * np.pi * f * (np.cos(a) * y - np.sin(a) * x) + p)


def check(images, fast, j=None):
    exact = (
        model(torch.as_tensor(images, device=device).float(), data_key="all_sessions")
        .cpu()
        .numpy()
    )
    if j is not None:
        exact = exact[:, j : j + 1]
    np.testing.assert_allclose(fast, exact, atol=0.006, rtol=0.005)
    return float(np.abs(fast - exact).max())


combos = np.array(list(itertools.product(angle, freq, phase)))
scores = np.empty((len(combos), 100), np.float32)
errors = []
for start in range(0, len(combos), 24):
    a, f, p = combos[start : start + 24].T[:, :, None, None]
    batch = (gray + amplitude * wave(X, Y, a, f, p))[:, None]
    scores[start : start + len(batch)] = predict(batch, grid)
    if start in (0, 7200):
        errors.append(check(batch[:3], scores[start : start + 3]))
    if start % 2400 == 0:
        print("grating search", start, "/", len(combos), flush=True)

best = combos[scores.argmax(0)]
base = predict(np.full((1, 1, 55, 55), gray), grid)[0]
curves = np.empty((100, 36, 2, 40), np.float32)
centers = []
for j in range(100):
    # Include the full convolutional receptive field around all four interpolation neighbors.
    pixel = (grid[0, 0, j, 0, :2].cpu().numpy() + 1) * 27
    left, top = np.clip(np.floor(pixel).astype(int) - margin, 0, 55 - crop)
    region = np.s_[top : top + crop, left : left + crop]
    g = grid[:, :, j : j + 1].clone()
    g[..., :2] = torch.as_tensor(
        (pixel - [left, top]) * 2 / (crop - 1) - 1, device=device
    )
    cx, cy = (pixel[0] - 27) * 0.2, (27 - pixel[1]) * 0.2
    centers.append([cx, cy])
    disks = (X[region] - cx) ** 2 + (Y[region] - cy) ** 2 < radius[:, None, None] ** 2
    masks, inverse = np.unique(
        np.concatenate([disks, ~disks]), axis=0, return_inverse=True
    )
    waves = wave(X[region] - cx, Y[region] - cy, *best[j, :2], phase[:, None, None])
    stimuli = (gray + amplitude * waves[:, None] * masks).reshape(-1, 1, crop, crop)
    res = np.concatenate(
        [predict(b, g) for b in np.array_split(stimuli, (len(stimuli) + 63) // 64)]
    )
    curves[j] = (res.reshape(36, -1)[:, inverse] - base[j]).reshape(36, 2, 40)
    # Validate crop, coordinate transform and mixed precision against ordinary inference.
    r = 7
    disk = (X - cx) ** 2 + (Y - cy) ** 2 < radius[r] ** 2
    ordinary_inputs = gray + amplitude * wave(
        X - cx, Y - cy, *best[j, :2], phase[3]
    ) * np.stack([disk, ~disk])
    errors.append(
        check(ordinary_inputs[:, None], (curves[j, 3, :, r] + base[j])[:, None], j)
    )
    if (j + 1) % 10 == 0:
        print("tuning", j + 1, "/ 100", flush=True)

assert np.isfinite(curves).all() and len(np.unique(ids)) == 100
peaks = curves[:, :, 0].max(-1)
first95 = (curves[:, :, 0] > 0.95 * peaks[:, :, None]).argmax(-1)
at95 = np.take_along_axis(curves[:, :, 0], first95[:, :, None], -1).squeeze(-1)
chosen = np.where(peaks > 0, at95, -np.inf).argmax(1)
idx = np.arange(100)
response95 = at95[idx, chosen]
valid = response95 > 1e-8
gsf = np.where(valid, radius[first95[idx, chosen]], np.nan)
si = np.full(100, np.nan)
si[valid] = 1 - curves[idx, chosen, 0, -1][valid] / response95[valid]
np.savez_compressed(
    out / "curves.npz",
    neuron_id=ids,
    population=labels,
    radius_deg=radius,
    phase_rad=phase,
    aperture=["disk", "annulus"],
    response_above_gray=curves,
    gray_response=base,
    aperture_center_xy_deg=centers,
    preferred_orientation_sf_phase=best,
    selected_phase_index=chosen,
    radius_95_deg=gsf,
    suppression_index=si,
)
with (out / "neurons.csv").open("w") as fp:
    w = csv.writer(fp)
    w.writerow(
        [
            "neuron_id",
            "population",
            "orientation_rad",
            "frequency_cpd",
            "selected_phase_rad",
            "radius_95_deg",
            "suppression_index",
        ]
    )
    w.writerows(zip(ids, labels, best[:, 0], best[:, 1], phase[chosen], gsf, si))
summary = {}
for pop in ("exc", "inh"):
    use = (labels == pop) & valid
    summary[pop] = dict(
        count=int((labels == pop).sum()),
        valid=int(use.sum()),
        median_radius95_deg=float(np.median(gsf[use])),
        median_si=float(np.median(si[use])),
        si_over_0p1=int((si[use] > 0.1).sum()),
    )
write_json(
    out / "summary.json",
    dict(
        checkpoint=ckpt,
        population="held-out subset 1",
        seed=0,
        positions_file=str(source),
        positions_sha256=sha256(source),
        pixel_range=[-1.8347, 2.1465],
        field_width_deg=11,
        image_width_px=55,
        full_field_search="36 orientations [0,pi), 11 frequencies 0.5-1.5 c/deg, 36 phases [0,2pi)",
        frequency_boundary_counts=[
            int((best[:, 1] == f).sum()) for f in (freq[0], freq[-1])
        ],
        radius95="First sampled disk radius above 95% of phase peak; select phase maximizing response there",
        suppression_index="1 - response at 5.5 deg / response at selected radius95, both above gray",
        precision="FP16 convolution, FP32 readout, validated against ordinary full-frame FP32 on each neuron",
        max_validation_abs_error=max(errors),
        summary=summary,
    ),
)
print(summary, flush=True)
