"""Plot the measured panels of Figure 2 or Figure 3 from the archived results."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COLORS = {
    "BRCNN": "#236991",
    "Energy": "#be7032",
    "BCNN": "#52875c",
    "One-layer BRCNN": "#976eaa",
}


def plot(dataset, output):
    scores = pd.read_csv(HERE / f"{dataset}_scores.csv").query("metric == 'CCnorm'")
    neurons = pd.read_csv(HERE / f"{dataset}_neurons.csv")
    pairs = pd.read_csv(HERE / f"{dataset}_comparisons.csv").query("metric == 'CCnorm'")
    groups = scores.group.unique()
    names = [name for name in COLORS if name in set(scores.model)]
    fig = plt.figure(figsize=(14, 5), layout="constrained")
    grid = fig.add_gridspec(1, 4, width_ratios=[1.4, 1, 1.4, 1])
    ax = fig.add_subplot(grid[0])
    hist = grid[1].subgridspec(len(names), 2)
    meis = grid[2].subgridspec(3, len(names))
    bins = np.linspace(-1, 1, 21)
    for i, name in enumerate(names):
        rows = scores[scores.model == name].set_index("group").loc[groups]
        x = np.arange(2) + (i - (len(names) - 1) / 2) * 0.17
        ax.bar(
            x,
            rows["mean"],
            width=0.16,
            label=name,
            color=COLORS[name],
            yerr=[rows["mean"] - rows.ci_low, rows.ci_high - rows["mean"]],
        )
        for j, group in enumerate(groups):
            test = pairs[(pairs.group == group) & (pairs.other_model == name)]
            if len(test) and test.holm_p.iloc[0] < 0.05:
                ax.text(x[j], rows.ci_high.iloc[j], "*", ha="center", va="bottom")
            h = fig.add_subplot(hist[i, j])
            values = neurons[(neurons.group == group) & (neurons.model == name)].ccnorm
            h.stairs(
                100 * np.histogram(values, bins)[0] / len(values),
                bins,
                fill=True,
                color=COLORS[name],
            )
            h.axvline(values.mean(), color="black", linewidth=1)
            if i == 0:
                h.set_title(group.split()[0])
            if i == len(names) - 1:
                h.set_xlabel("CCnorm")
        suffix = (
            "multistart_meis" if (dataset, name) == ("simulation", "BCNN") else "meis"
        )
        with np.load(HERE / f"{dataset}_{name}_{suffix}.npz") as data:
            midpoint = data["limits"].mean()
            for j, image in enumerate(data["images"]):
                h = fig.add_subplot(meis[j, i])
                h.imshow(image - midpoint, cmap="gray", vmin=-1.35, vmax=1.35)
                h.axis("off")
                if j == 0:
                    h.set_title(name.replace("One-layer ", "One-layer\n"), fontsize=9)
    ax.set_xticks(range(2), groups)
    ax.set_ylabel("Mean CCnorm")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(grid[3])
    sizes = pd.read_csv(HERE / "size_tuning.csv").query("dataset == @dataset")
    ax.plot(sizes.radius_deg, sizes["mean"])
    ax.fill_between(
        sizes.radius_deg.to_numpy(),
        (sizes["mean"] - sizes.sd).to_numpy(),
        (sizes["mean"] + sizes.sd).to_numpy(),
        alpha=0.2,
    )
    ax.set(xlabel="Grating radius (deg)", ylabel="Fraction of peak response")
    if dataset == "macaque":
        ax.set_xscale("log")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["simulation", "macaque"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.dataset, args.output)
