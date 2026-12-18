#!/usr/bin/env python3
"""Plot the masking ablation results reported in the paper table.

Examples
--------
python plot_masking_ablation.py
python plot_masking_ablation.py --metric mse
python plot_masking_ablation.py --metric mae --output figures/masking_ablation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


RATIOS = ["1:9", "3:7", "5:5", "8:2"]

# Values follow the order MAE, MSE.
RESULTS = {
    "Berkeley": {
        6: {
            "random_point": (0.0549, 0.0121),
            "random_block": [
                (0.0545, 0.0120),
                (0.0537, 0.0117),
                (0.0524, 0.0113),
                (0.0545, 0.0120),
            ],
            "topology_block": [
                (0.0549, 0.0121),
                (0.0538, 0.0116),
                (0.0527, 0.0114),
                (0.0543, 0.0118),
            ],
        },
        9: {
            "random_point": (0.0552, 0.0123),
            "random_block": [
                (0.0555, 0.0123),
                (0.0559, 0.0125),
                (0.0552, 0.0121),
                (0.0565, 0.0127),
            ],
            "topology_block": [
                (0.0547, 0.0121),
                (0.0571, 0.0129),
                (0.0539, 0.0120),
                (0.0536, 0.0119),
            ],
        },
    },
    "Dublin": {
        6: {
            "random_point": (0.0552, 0.0091),
            "random_block": [
                (0.0554, 0.0092),
                (0.0571, 0.0097),
                (0.0551, 0.0090),
                (0.0552, 0.0091),
            ],
            "topology_block": [
                (0.0550, 0.0091),
                (0.0554, 0.0092),
                (0.0544, 0.0089),
                (0.0544, 0.0089),
            ],
        },
        9: {
            "random_point": (0.0567, 0.0096),
            "random_block": [
                (0.0561, 0.0094),
                (0.0548, 0.0090),
                (0.0564, 0.0094),
                (0.0558, 0.0092),
            ],
            "topology_block": [
                (0.0565, 0.0095),
                (0.0552, 0.0092),
                (0.0551, 0.0091),
                (0.0550, 0.0091),
            ],
        },
    },
}


COLORS = {
    "random_point": "#6B7280",
    "random_block": "#E68613",
    "topology_block": "#1877B8",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metric",
        choices=("mae", "mse"),
        default="mae",
        help="Metric to draw (default: mae).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path without an extension. By default, files are written "
            "next to this script as masking_ablation_<metric>.pdf/.png."
        ),
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def plot(metric: str, output: Path, dpi: int) -> None:
    metric_index = 0 if metric == "mae" else 1
    metric_label = metric.upper()
    cities = ["Berkeley", "Dublin"]
    horizons = [6, 9]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.linewidth": 1.1,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.2, 5.0),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    all_values = []
    for city in cities:
        for horizon in horizons:
            result = RESULTS[city][horizon]
            all_values.append(result["random_point"][metric_index])
            for method in ("random_block", "topology_block"):
                all_values.extend(v[metric_index] for v in result[method])

    value_range = max(all_values) - min(all_values)
    padding = max(value_range * 0.10, 0.00015)
    y_limits = (min(all_values) - padding, max(all_values) + padding)

    for row, city in enumerate(cities):
        for col, horizon in enumerate(horizons):
            ax = axes[row, col]
            result = RESULTS[city][horizon]
            x = list(range(len(RATIOS)))

            random_values = [
                pair[metric_index] for pair in result["random_block"]
            ]
            topology_values = [
                pair[metric_index] for pair in result["topology_block"]
            ]
            point_value = result["random_point"][metric_index]

            ax.plot(
                x,
                random_values,
                color=COLORS["random_block"],
                marker="o",
                markersize=5.5,
                linewidth=2.0,
                label="Random block",
                zorder=3,
            )
            ax.plot(
                x,
                topology_values,
                color=COLORS["topology_block"],
                marker="s",
                markersize=5.5,
                linewidth=2.0,
                label="Topology-aware block",
                zorder=3,
            )
            ax.axhline(
                point_value,
                color=COLORS["random_point"],
                linestyle=(0, (5, 3)),
                linewidth=1.7,
                label="Random point",
                zorder=2,
            )

            # Emphasize the best result in each city/horizon panel.
            candidates = random_values + topology_values + [point_value]
            best = min(candidates)
            if best == point_value:
                ax.scatter(
                    3.18,
                    best,
                    marker="*",
                    s=85,
                    color=COLORS["random_point"],
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=5,
                )
            else:
                series = random_values if best in random_values else topology_values
                color_key = "random_block" if best in random_values else "topology_block"
                ax.scatter(
                    series.index(best),
                    best,
                    marker="*",
                    s=95,
                    color=COLORS[color_key],
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=5,
                )

            ax.set_title(f"{city}  |  Horizon {horizon}")
            ax.set_xticks(x, RATIOS)
            ax.set_xlim(-0.18, 3.25)
            ax.set_ylim(*y_limits)
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            ax.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.75)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(width=1.1, length=3.5)

            if row == 1:
                ax.set_xlabel("History:Future ratio")
            if col == 0:
                ax.set_ylabel(metric_label)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        handlelength=2.8,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {output.with_suffix('.pdf')}")
    print(f"Saved {output.with_suffix('.png')}")


def main() -> None:
    args = parse_args()
    default_output = Path(__file__).with_name(f"masking_ablation_{args.metric}")
    plot(args.metric, args.output or default_output, args.dpi)


if __name__ == "__main__":
    main()
