"""Image-paired leave-one-image-out inference on matched neurons and fixed fits."""

from pathlib import Path
import csv
import numpy as np
from scipy.stats import t

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "data"
MAC_NAMES = ["BRCNN", "One-layer BRCNN", "Energy", "BCNN"]
SIM_NAMES = ["BRCNN", "Energy", "BCNN"]


def inputs(dataset):
    if dataset == "simulation":
        z = np.load(DATA / "simulated_responses.npz")
        pred = [
            np.load(DATA / f"simulation_{name}_predictions.npy", mmap_mode="r")
            for name in SIM_NAMES
        ]
        for group, ids in [
            ("Training neurons", np.r_[0:20000, 37500:42500]),
            ("Held-out neurons", np.r_[20000:37500, 42500:46875]),
        ]:
            yield (
                group,
                ids,
                z["means"][:, ids],
                z["noise"][:, ids],
                [p[:, ids] for p in pred],
            )
        return
    for subject, group in [(31, "Training macaque"), (30, "Held-out macaque")]:
        with np.load(DATA / f"macaque_{subject}.npz") as data:
            means = data["means"]
            yield (
                group,
                np.arange(means.shape[1]),
                means,
                data["variances"] / data["repeats"],
                [data[name] for name in MAC_NAMES],
            )


def stats(y, noise, p):
    # Row zero includes all images. Subsequent rows omit one image at a time.
    valid = np.isfinite(y)

    def totals(a):
        a = np.where(valid, a, 0.0)
        return np.vstack([a.sum(0), a.sum(0) - a])

    n = totals(valid.astype(float))
    sy = totals(y)
    sp = totals(p)
    vy = totals(y * y) - sy**2 / n
    vp = totals(p * p) - sp**2 / n
    r = (totals(p * y) - sp * sy / n) / np.sqrt(vy * vp)
    ceiling = np.sqrt(np.maximum(1 - (totals(noise) / n) / (vy / (n - 1)), 0))
    return r, np.divide(r, ceiling, out=np.full_like(r, np.nan), where=ceiling > 0.1)


def export(dataset):
    names = MAC_NAMES if dataset == "macaque" else SIM_NAMES
    per = []
    comparisons = []
    summary = []
    for grp, ids, means, noise, preds in inputs(dataset):
        assert np.isfinite(noise[np.isfinite(means)]).all()
        modeled = []
        for name, p in zip(names, preds):
            blocks = []
            for start in range(0, len(ids), 512):
                sl = slice(start, start + 512)
                blocks.append(stats(means[:, sl], noise[:, sl], p[:, sl].astype(float)))
            modeled.append(
                [np.concatenate([b[j] for b in blocks], axis=1) for j in (0, 1)]
            )
        for j, metric in enumerate(["Trial-averaged r", "CCnorm"]):
            ok = np.logical_and.reduce([np.isfinite(m[j]).all(0) for m in modeled])
            point = np.array([m[j][:, ok].mean(1) for m in modeled])
            n = means.shape[0]
            for i, name in enumerate(names):
                full = point[i, 0]
                half_width = (
                    t.ppf(0.975, n - 1) * np.sqrt(n - 1) * point[i, 1:].std(ddof=0)
                )
                summary.append(
                    [
                        grp,
                        name,
                        metric,
                        int(ok.sum()),
                        full,
                        full - half_width,
                        full + half_width,
                    ]
                )
                if j == 1:
                    per.extend(
                        zip(
                            [grp] * ok.sum(),
                            [name] * ok.sum(),
                            ids[ok],
                            modeled[i][j][0, ok],
                        )
                    )
                if i == 0:
                    continue
                delta = point[0] - point[i]
                se = delta[1:].std(ddof=0) * np.sqrt(n - 1)
                comparisons.append(
                    [
                        grp,
                        name,
                        metric,
                        delta[0],
                        se,
                        2 * t.sf(abs(delta[0] / se), df=n - 1),
                    ]
                )
    ps = np.array([r[-1] for r in comparisons])
    order = ps.argsort()
    adj = np.empty_like(ps)
    adj[order] = np.minimum(
        1, np.maximum.accumulate(ps[order] * np.arange(len(ps), 0, -1))
    )
    for row, p in zip(comparisons, adj):
        row.append(p)
    for suffix, header, rows in [
        ("neurons", ["group", "model", "neuron_index", "ccnorm"], per),
        (
            "scores",
            ["group", "model", "metric", "n", "mean", "ci_low", "ci_high"],
            summary,
        ),
        (
            "comparisons",
            [
                "group",
                "other_model",
                "metric",
                "brcnn_minus_other",
                "jackknife_se",
                "p",
                "holm_p",
            ],
            comparisons,
        ),
    ]:
        with (OUT / f"{dataset}_{suffix}.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)


if __name__ == "__main__":
    import sys

    export(sys.argv[1])
