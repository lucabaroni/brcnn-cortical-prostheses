"""Rescore archived neuron-wise correlations using the appendix CCnorm eligibility rule."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "data"
MACAQUE = DATA / "macaque_30.npz"


def ceilings(dataset, neuron_ids, image_ids):
    if dataset == "macaque":
        with np.load(MACAQUE) as data:
            np.testing.assert_array_equal(data["image_ids"], image_ids)
            y = data["means"]
            with np.errstate(invalid="ignore"):
                noise = data["variances"] / data["repeats"]
    else:
        with np.load(DATA / "simulated_responses.npz") as data:
            y = data["means"][:, neuron_ids]
            noise = data["noise"][:, neuron_ids]
            np.testing.assert_array_equal(image_ids, np.arange(len(y)))
    # Require a ceiling > .1 on all images and every leave-one-image-out subset.
    blocks = []
    for start in range(0, len(neuron_ids), 512):
        obs = y[:, start : start + 512].astype(float)
        valid = np.isfinite(obs)
        centered = np.where(valid, obs - np.nanmean(obs, axis=0), 0.0)
        counts = valid.sum(axis=0)
        var_sum = (centered**2).sum(axis=0)
        trial_noise = np.where(valid, noise[:, start : start + 512], 0.0).astype(float)
        assert np.isfinite(trial_noise).all()

        def all_and_deletions(total, removed):
            return np.vstack([total, total - removed])

        n = all_and_deletions(counts, valid)
        ss = all_and_deletions(var_sum, centered**2 * counts / (counts - 1))
        err = all_and_deletions(trial_noise.sum(axis=0), trial_noise)
        cc = np.sqrt(np.maximum(0, 1 - err / n * (n - 1) / ss))
        blocks.append(np.where((cc > 0.1).all(axis=0), cc[0], np.nan))
    return np.concatenate(blocks)


def summaries(error_distribution, archive):
    rows = json.loads((OUT / "conditions.json").read_text())
    if archive != OUT:
        assert (
            json.loads((archive / "manifest.json").read_text())["configurations"]
            == rows
        )
    output = []
    for dataset in ["macaque", "lsv1m"]:
        with np.load(archive / f"{dataset}_brcnn_seed_0.npz") as reference:
            ids = reference["neuron_ids"]
            images = reference["image_ids"]
        cc = ceilings(dataset, ids, images)
        keep = np.isfinite(cc)
        for family in ["brcnn", "energy"]:
            seeds = []
            for seed in range(3 if dataset == "macaque" else 1):
                key = f"{dataset}_{family}_seed_{seed}"
                with np.load(archive / f"{key}.npz") as z:
                    np.testing.assert_array_equal(ids, z["neuron_ids"])
                    np.testing.assert_array_equal(images, z["image_ids"])
                    raw = z["correlations"][:, keep]
                assert not np.isinf(raw).any()
                scores = (np.nan_to_num(raw) / cc[keep]).mean(axis=1)
                seeds.append(scores)
            scores = np.mean(seeds, axis=0)
            for kind in ["orientation", "position", "combined"]:
                for level in range(7):
                    idx = [
                        i
                        for i, r in enumerate(rows)
                        if r["noise"] == "baseline"
                        and level == 0
                        or (r["noise"], r["condition"], r["level"])
                        == (error_distribution, kind, level)
                    ]
                    assert len(idx) == (20 if level else 1)
                    draws = scores[idx]
                    first = rows[idx[0]]
                    output.append(
                        dict(
                            dataset=dataset,
                            model=family,
                            error=kind,
                            level=level,
                            radial_rms_deg=first["position_deg"],
                            orientation_sd_deg=first["orientation_deg"],
                            n_neurons=int(keep.sum()),
                            mean=draws.mean(),
                            draw_p025=np.percentile(draws, 2.5),
                            draw_p975=np.percentile(draws, 97.5),
                        )
                    )
    return output


def draw_row(axes, rows, dataset, show_ticks):
    for ax, kind, field in zip(
        axes,
        ["orientation", "position", "combined"],
        ["orientation_sd_deg", "radial_rms_deg", "level"],
    ):
        ax.axhline(0, color=".65", lw=0.8)
        for family, label, color in [
            ("brcnn", "BRCNN", "#236991"),
            ("energy", "Energy", "#be7032"),
        ]:
            series = [
                r
                for r in rows
                if (r["dataset"], r["model"], r["error"]) == (dataset, family, kind)
            ]
            x = [r[field] for r in series]
            ax.fill_between(
                x,
                [r["draw_p025"] for r in series],
                [r["draw_p975"] for r in series],
                color=color,
                alpha=0.2,
                linewidth=0,
            )
            ax.plot(
                x,
                [r["mean"] for r in series],
                color=color,
                marker="o",
                ms=4,
                label=label,
            )
        if kind == "combined":
            ax.set_xticks(
                x,
                [
                    f"{r['radial_rms_deg']:g}\n{r['orientation_sd_deg']:g}"
                    for r in series
                ],
            )
        elif kind == "orientation":
            ax.set_xticks([0, 15, 30, 45, 60, 90])
        else:
            ax.set_xticks([0, 0.5, 1, 1.5, 2])
        ax.tick_params(axis="x", labelbottom=show_ticks)


def plot_summary_figure(variant, output):
    distributions = ["gaussian", "fixed"] if variant == "combined" else [variant]
    # Read the same evaluated means and draw percentiles used by the individual figures.
    data = {}
    for distribution in distributions:
        with (output / f"{distribution}_ccnorm_scores.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            if distribution == "fixed":
                r["radial_rms_deg"] = r.pop("displacement_deg")
                r["orientation_sd_deg"] = r.pop("offset_magnitude_deg")
            for field in [
                "level",
                "radial_rms_deg",
                "orientation_sd_deg",
                "mean",
                "draw_p025",
                "draw_p975",
            ]:
                r[field] = float(r[field])
        data[distribution] = rows
    plt.rcParams.update(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    datasets = [("macaque", "Macaque"), ("lsv1m", "LSV1M")]
    group_size = len(distributions)
    figure_height = 6.95 if group_size == 2 else 4.35
    fig = plt.figure(figsize=(8.5, figure_height))
    heights = [1] * group_size + [0.17] + [1] * group_size
    layout = fig.add_gridspec(
        len(heights),
        3,
        height_ratios=heights,
        left=0.21,
        right=0.984,
        bottom=0.79 / figure_height,
        top=1 - 0.42 / figure_height,
        wspace=0.20,
        hspace=0.16,
    )
    rows = [
        (dataset, name, distribution)
        for dataset, name in datasets
        for distribution in distributions
    ]
    for index, (dataset, name, distribution) in enumerate(rows):
        slot = index if index < group_size else index + 1
        last_row = index == len(rows) - 1
        axes = [fig.add_subplot(layout[slot, col]) for col in range(3)]
        draw_row(axes, data[distribution], dataset, show_ticks=last_row)
        for col, ax in enumerate(axes):
            ax.set_ylim(-0.125, 0.66)
            ax.set_yticks([0, 0.2, 0.4, 0.6])
            ax.tick_params(axis="y", labelleft=col == 0)
            ax.set_ylabel(r"CC$_{\mathrm{norm}}$", labelpad=3)
        box = axes[0].get_position()
        y = (box.y0 + box.y1) / 2
        fig.text(
            0.008,
            y + 0.09 / figure_height,
            name,
            fontsize=10.5,
            weight="bold",
            va="center",
        )
        fig.text(
            0.008,
            y - 0.09 / figure_height,
            "Gaussian error" if distribution == "gaussian" else "Fixed-size error",
            fontsize=10.5,
            va="center",
        )
        if index == 0:
            for ax, title in zip(
                axes, ["Orientation error", "Position error", "Combined errors"]
            ):
                ax.set_title(title, fontsize=12.5, pad=8)
            axes[2].legend(
                frameon=False, loc="upper right", fontsize=9, borderaxespad=0.2
            )
        if last_row:
            orientation = (
                "Orientation SD (°)"
                if variant == "gaussian"
                else "Orientation error (°)"
            )
            position = (
                "RMS displacement (°)"
                if variant == "gaussian"
                else "Displacement (° visual angle)"
            )
            for ax, label in zip(
                axes, [orientation, position, position + "\n" + orientation]
            ):
                ax.set_xlabel(label)
    for extension in ["pdf", "png"]:
        fig.savefig(output / f"{variant}_map_errors_ccnorm.{extension}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "distribution",
        choices=["gaussian", "fixed", "combined"],
        nargs="?",
        default="gaussian",
    )
    parser.add_argument(
        "--archive", type=Path, default=OUT, help="Perturbation inference directory"
    )
    parser.add_argument("--output", type=Path, default=Path("recomputed/map_errors"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    distribution = args.distribution
    if distribution == "combined":
        plot_summary_figure(distribution, args.output)
        raise SystemExit(0)
    rows = summaries(distribution, args.archive)
    position_key = "displacement_deg" if distribution == "fixed" else "radial_rms_deg"
    orientation_key = (
        "offset_magnitude_deg" if distribution == "fixed" else "orientation_sd_deg"
    )
    with (args.output / f"{distribution}_ccnorm_scores.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                position_key
                if k == "radial_rms_deg"
                else orientation_key
                if k == "orientation_sd_deg"
                else k
                for k in rows[0]
            ]
        )
        writer.writerows(r.values() for r in rows)
    plot_summary_figure(distribution, args.output)
