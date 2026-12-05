"""Image optimization and visual grating stimuli for the macaque experiments."""

import itertools
import numpy as np
import torch
from featurevis.ops import GaussianBlur
from scipy.optimize import curve_fit
import imagen
from imagen.image import BoundingBox

RES = 46
SIZE = 2.67
RADII = np.logspace(-2, np.log10(2), 40)
PHASES = np.linspace(0, 2 * np.pi, 37)[:-1]
ORIENTATIONS = np.linspace(0, np.pi, 37)[:-1]
FREQUENCIES = np.arange(0.25, 6.001, 0.25)


def parameters():
    return dict(
        bounds=BoundingBox(points=((-SIZE / 2, -SIZE / 2), (SIZE / 2, SIZE / 2))),
        xdensity=RES / SIZE,
        ydensity=RES / SIZE,
    )


def grating(orientation, frequency, phase, x=0.0, y=0.0):
    return imagen.SineGrating(
        orientation=float(orientation),
        frequency=float(frequency),
        phase=float(phase),
        x=float(x),
        y=float(y),
        offset=-1,
        scale=2,
        **parameters(),
    )().astype("float32")


def predict(model, images, device, batch=32):
    with torch.no_grad():
        output = torch.cat(
            [
                model(b.to(device), data_key="all_sessions").cpu()
                for b in torch.as_tensor(images, dtype=torch.float32).split(batch)
            ]
        )
    assert torch.isfinite(output).all()
    return output.numpy()


def full_field(model, device, lo, hi):
    combinations = np.array(list(itertools.product(ORIENTATIONS, FREQUENCIES, PHASES)))
    best, indices = None, None
    for start in range(0, len(combinations), 32):
        batch = np.stack([grating(*c) for c in combinations[start : start + 32]])[
            :, None
        ]
        response = predict(model, (lo + hi) / 2 + (hi - lo) / 2 * batch, device)
        local = response.argmax(0)
        values = response[local, np.arange(response.shape[1])]
        if best is None:
            best, indices = values, local + start
        else:
            improved = values > best
            best[improved], indices[improved] = (
                values[improved],
                (local + start)[improved],
            )
    return combinations[indices], best


def dot_centres(model, ids, device, lo, hi):
    """Exhaust all 2x2 black/white dot positions; fit the legacy Gaussian form.

    Exhaustive stimulation replaces repeated random sampling of these same
    4,050 stimuli. Pixel coordinates refer to pixel centres, indexed from zero.
    """
    baseline = predict(model, np.full((1, 1, RES, RES), (lo + hi) / 2), device)[0]
    maps = np.zeros((len(ids), RES, RES), dtype=np.float64)
    positions = list(itertools.product(range(RES - 1), range(RES - 1), [-1, 1]))
    for start in range(0, len(positions), 32):
        batch = positions[start : start + 32]
        images = np.full((len(batch), 1, RES, RES), (lo + hi) / 2, dtype="float32")
        for j, (row, col, sign) in enumerate(batch):
            images[j, 0, row : row + 2, col : col + 2] = hi if sign > 0 else lo
        values = (predict(model, images, device) - baseline)[:, ids]
        for j, (row, col, sign) in enumerate(batch):
            maps[:, row : row + 2, col : col + 2] += values[j, :, None, None]
    yy, xx = np.mgrid[:RES, :RES]

    def gaussian(coords, amplitude, cx, cy, sx, sy, rho):
        x, y = coords
        a, b = (x - cx) / sx, (y - cy) / sy
        return amplitude * np.exp(
            -(a * a - 2 * rho * a * b + b * b) / (2 * (1 - rho * rho))
        )

    centres = np.full((len(ids), 3), np.nan)
    for j, field in enumerate(maps):
        positive = field.clip(0)
        if positive.std() < 1e-10:
            continue
        positive /= positive.std()
        cx, cy = (
            (positive * xx).sum() / positive.sum(),
            (positive * yy).sum() / positive.sum(),
        )
        try:
            fit, _ = curve_fit(
                gaussian,
                (xx.ravel(), yy.ravel()),
                positive.ravel(),
                p0=[positive.max(), cx, cy, 5, 5, 0],
                bounds=(
                    [0, 0, 0, 0.2, 0.2, -0.95],
                    [np.inf, RES - 1, RES - 1, RES, RES, 0.95],
                ),
                maxfev=5000,
            )
            error = np.mean((gaussian((xx, yy), *fit) - positive) ** 2)
            centres[j] = [fit[1], fit[2], error]
        except (ValueError, RuntimeError):
            pass
    return centres, maps


def optimize_meis(model, ids, device, lo, hi, steps=1000):
    # A sum of independent per-image objectives gives the same update as
    # separate single-neuron optimizations, because the model is in eval mode.
    gen = torch.Generator().manual_seed(42)
    initial = torch.randn(1, 1, RES, RES, generator=gen) * 0.15
    x = initial.repeat(len(ids), 1, 1, 1).to(device)

    def normalize(images):
        mean = images.mean(dim=(1, 2, 3), keepdim=True)
        std = images.flatten(1).std(dim=1).reshape(-1, 1, 1, 1)
        return (images - mean) * (0.15 / (std + 1e-9)) + (lo + hi) / 2

    blur = GaussianBlur(1.0)
    x = normalize(x).clamp(lo, hi).detach().requires_grad_(True)
    chosen = torch.tensor(ids, device=device)
    best = torch.full((len(ids),), -torch.inf, device=device)
    best_images = x.detach().clone()
    trace = []
    for step in range(steps + 1):
        responses = model(x, data_key="all_sessions")[
            torch.arange(len(ids), device=device), chosen
        ]
        assert torch.isfinite(responses).all()
        with torch.no_grad():
            better = responses > best
            best[better], best_images[better] = responses[better], x[better]
        if step % 100 == 0 or step == steps:
            trace.append(responses.detach().cpu().numpy())
        if step == steps:
            break
        (gradient,) = torch.autograd.grad(responses.sum(), x)
        assert torch.isfinite(gradient).all()
        with torch.no_grad():
            x = normalize(x + 10 * blur(gradient)).clamp(lo, hi)
        x = x.detach().requires_grad_(True)
    return best_images.detach().cpu().numpy()[:, 0], best.cpu().numpy(), np.stack(trace)


def tuning(model, neuron, centre, preferred, device, lo, hi):
    # Imagen uses cell centres: pixel 0 is half a pixel inside the bounds.
    x = ((float(centre[0]) + 0.5) / RES - 0.5) * SIZE
    y = -((float(centre[1]) + 0.5) / RES - 0.5) * SIZE
    disks = np.stack(
        [
            imagen.Disk(size=2 * r, smoothing=0, x=x, y=y, **parameters())()
            for r in RADII
        ]
    ).astype("float32")
    baseline = predict(model, np.full((1, 1, RES, RES), (lo + hi) / 2), device)[
        0, neuron
    ]
    all_curves = []
    for phase in PHASES:
        wave = grating(preferred[0], preferred[1], phase, x, y)
        stimuli = np.concatenate([disks * wave, (1 - disks) * wave])[:, None]
        responses = (
            predict(model, (lo + hi) / 2 + (hi - lo) / 2 * stimuli, device)[:, neuron]
            - baseline
        )
        all_curves.append(responses.reshape(2, len(RADII)))
    curves = np.stack(all_curves)
    # Legacy phase criterion: response at the first radius above 95% of peak.
    peaks = curves[:, 0].max(1)
    first95 = (curves[:, 0] > 0.95 * peaks[:, None]).argmax(1)
    ropt = curves[np.arange(len(PHASES)), 0, first95]
    phase_index = int(np.argmax(np.where(peaks > 0, ropt, -np.inf)))
    selected = curves[phase_index]
    valid = bool(peaks[phase_index] > 1e-8)
    gsf = float(RADII[first95[phase_index]]) if valid else float("nan")
    si = (
        float((ropt[phase_index] - selected[0, -1]) / ropt[phase_index])
        if valid
        else float("nan")
    )
    return curves, phase_index, baseline, gsf, si
