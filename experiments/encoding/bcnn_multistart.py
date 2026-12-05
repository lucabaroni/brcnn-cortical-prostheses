"""Select trial-10 MEIs by activation after matched random and legacy warm starts."""

import os
import numpy as np
import torch
from .models_and_meis import ex, digest, simulation


def main():
    from pathlib import Path

    output = Path(os.environ.get("OUTPUT_DIR", "recomputed/meis"))
    ids = [0, 1, 2]
    model, lo, hi, checkpoint = simulation("BCNN", ids)
    torch.set_num_threads(2)
    device = os.environ.get("PAPER_DEVICE", "cpu")
    model = model.to(device=device, memory_format=torch.channels_last)
    with np.load(output / "simulation_BCNN_meis.npz") as legacy:
        assert legacy["sha256"].item() == digest(checkpoint)
        np.testing.assert_array_equal(legacy["ids"], ids)
        old = torch.tensor(legacy["images"])[:, None]
        old_acts = legacy["activations"].copy()
    old = old.to(device)
    width = old.shape[-1]
    xy = torch.round((model.readout.positions + 1) * (width - 1) / 2).int()
    mid = (hi + lo) / 2

    def normalize(x):
        return (
            (x - x.mean((1, 2, 3), keepdim=True))
            * (0.15 / (x.flatten(1).std(1)[:, None, None, None] + 1e-9))
            + mid
        ).clamp(lo, hi)

    def translated(img, origin):
        return torch.stack(
            [
                torch.roll(img, (int(y - origin[1]), int(x - origin[0])), (-2, -1))
                for x, y in xy
            ]
        )

    starts = []
    seeds = [42, 43, 44, 45]
    for seed in seeds:
        base = torch.randn(old.shape[1:], generator=torch.Generator().manual_seed(seed))
        starts.append(normalize(translated(base.to(device), (width // 2, width // 2))))
    for i in ids:
        starts.append(translated(old[i], xy[i]))
    blur = ex.GaussianBlur(1.0)
    idx = torch.arange(len(ids), device=device)
    images, scores, traces = [], [], []
    for start_id, x in enumerate(starts):
        best = torch.full((len(ids),), -torch.inf, device=device)
        best_images = x.clone()
        trace = []
        for step in range(1001):
            x = (
                x.detach()
                .contiguous(memory_format=torch.channels_last)
                .requires_grad_(True)
            )
            response = model(x, data_key="all_sessions")[idx, idx]
            with torch.no_grad():
                improved = response > best
                best[improved] = response[improved]
                best_images[improved] = x[improved]
                if step % 100 == 0:
                    trace.append(response.cpu().numpy().copy())
            if step < 1000:
                (grad,) = torch.autograd.grad(response.sum(), x)
                x = normalize(x.detach() + 10 * blur(grad))
        print(start_id, best.tolist(), flush=True)
        images.append(best_images[:, 0].cpu().numpy())
        scores.append(best.cpu().numpy())
        traces.append(trace)
    scores = np.array(scores)
    assert np.isfinite(scores).all()
    winner = scores.argmax(0)
    selected = np.array(images)[winner, ids]
    with torch.no_grad():
        acts = (
            model(
                torch.tensor(selected, device=device)[:, None], data_key="all_sessions"
            )
            .diag()
            .cpu()
            .numpy()
        )
        gray = (
            model(torch.full_like(old, mid), data_key="all_sessions")
            .diag()
            .cpu()
            .numpy()
        )
    np.testing.assert_allclose(acts, scores[winner, ids], rtol=1e-5, atol=1e-5)
    assert (acts >= old_acts - 1e-5).all()
    dest = output / "simulation_BCNN_multistart_meis.npz"
    tmp = dest.with_suffix(f".{os.getpid()}.npz")
    np.savez(
        tmp,
        images=selected,
        activations=acts,
        gray=gray,
        original_activations=old_acts,
        ids=ids,
        limits=[lo, hi],
        checkpoint=str(checkpoint),
        sha256=digest(checkpoint),
        starts=[f"seed_{s}" for s in seeds] + [f"translated_original_{i}" for i in ids],
        winner=winner,
        scores=scores,
        trace=np.array(traces),
        readout_xy=(model.readout.positions.cpu().numpy() + 1) * (width - 1) / 2,
    )
    tmp.replace(dest)


if __name__ == "__main__":
    main()
