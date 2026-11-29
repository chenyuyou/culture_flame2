"""
Plotting script for Paper Fig. 5 (Section 4.5):
Spatial snapshots (L = 50, 2 cultural weight groups x 2 strategies = 4 states)
at b in {1.2, 1.8, 7.0}.
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from plotting.style import apply_paper_style, save_figure


COLORS = [
    "#de425b",  # 0: Self-Interested Defector
    "#bad0af",  # 1: Self-Interested Cooperator
    "#f3babc",  # 2: Other-Regarding Defector
    "#488f31",  # 3: Other-Regarding Cooperator
]

STATE_LABELS = [
    "Self-Interested Defector",
    "Self-Interested Cooperator",
    "Other-Regarding Defector",
    "Other-Regarding Cooperator",
]

LEGEND_ORDER = [0, 2, 1, 3]


def main():
    parser = argparse.ArgumentParser(description="Plot Paper Fig. 5 (2-type spatial snapshots).")
    parser.add_argument("--data_dir", type=str, default="results/fig5_snapshots_2type")
    parser.add_argument("--output_dir", type=str, default="figures/fig5")
    parser.add_argument("--L", type=int, default=50)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--b_values", type=float, nargs="+", default=[1.2, 1.8, 7.0])
    args = parser.parse_args()

    apply_paper_style()
    cmap = ListedColormap(COLORS)
    patches = [mpatches.Patch(color=COLORS[idx], label=STATE_LABELS[idx]) for idx in LEGEND_ORDER]

    subplot_w = 5.5
    fig_w = len(args.b_values) * subplot_w + subplot_w * 0.35
    fig, axes = plt.subplots(1, len(args.b_values), figsize=(fig_w, subplot_w))
    if len(args.b_values) == 1:
        axes = [axes]

    fig.suptitle("Spatial Snapshots", fontsize=22, x=0.42, y=0.92)

    for ax, b_val in zip(axes, args.b_values):
        fpath = os.path.join(args.data_dir, f"snapshot_L{args.L}_b{b_val:.2f}_step{args.steps}.npy")
        if os.path.exists(fpath):
            grid = np.load(fpath)
            ax.imshow(
                grid,
                cmap=cmap,
                vmin=0,
                vmax=3,
                origin="lower",
                extent=[-0.5, grid.shape[1] - 0.5, -0.5, grid.shape[0] - 0.5],
            )
            ax.set_title(f"b = {b_val:.1f}", fontsize=18)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
            ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
            ax.grid(which="minor", color="black", linestyle="-", linewidth=0.5)
            ax.tick_params(which="minor", size=0)
        else:
            print(f"Warning: snapshot not found: {fpath}")
            ax.set_title(f"b = {b_val:.1f} (Missing)", fontsize=18, color="red")
            ax.text(0.5, 0.5, "Data Not Found", ha="center", va="center", transform=ax.transAxes, color="red")

    axes[-1].legend(handles=patches, loc="center left", bbox_to_anchor=(1.05, 0.5), fontsize=12, frameon=False)
    fig.tight_layout(rect=[0, 0, 0.82, 0.90])
    save_figure(fig, "fig5_spatial_snapshots_2type", args.output_dir)


if __name__ == "__main__":
    main()
