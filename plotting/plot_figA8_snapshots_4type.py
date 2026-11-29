"""
Plotting script for Paper Fig. A.8 (Appendix A.2):
Spatial snapshots (L = 50, 4 cultural weight groups x 2 strategies = 8 states)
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
    "#a50026",  # 0: Strongly Self-Interested Defector
    "#e0f3f8",  # 1: Strongly Self-Interested Cooperator
    "#f46d43",  # 2: Weakly Self-Interested Defector
    "#abd9e9",  # 3: Weakly Self-Interested Cooperator
    "#fdae61",  # 4: Weakly Other-Regarding Defector
    "#74add1",  # 5: Weakly Other-Regarding Cooperator
    "#fee090",  # 6: Strongly Other-Regarding Defector
    "#4575b4",  # 7: Strongly Other-Regarding Cooperator
]

STATE_LABELS = [
    "Strongly Self-Interested Defector",
    "Strongly Self-Interested Cooperator",
    "Weakly Self-Interested Defector",
    "Weakly Self-Interested Cooperator",
    "Weakly Other-Regarding Defector",
    "Weakly Other-Regarding Cooperator",
    "Strongly Other-Regarding Defector",
    "Strongly Other-Regarding Cooperator",
]

LEGEND_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def main():
    parser = argparse.ArgumentParser(description="Plot Paper Fig. A.8 (4-type spatial snapshots).")
    parser.add_argument("--data_dir", type=str, default="results/figA8_snapshots_4type")
    parser.add_argument("--output_dir", type=str, default="figures/figA8")
    parser.add_argument("--L", type=int, default=50)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--b_values", type=float, nargs="+", default=[1.2, 1.8, 7.0])
    args = parser.parse_args()

    apply_paper_style()
    cmap = ListedColormap(COLORS)
    patches = [mpatches.Patch(color=COLORS[idx], label=STATE_LABELS[idx]) for idx in LEGEND_ORDER]

    subplot_w = 5.5
    fig_w = len(args.b_values) * subplot_w + subplot_w * 0.42
    fig, axes = plt.subplots(1, len(args.b_values), figsize=(fig_w, subplot_w))
    if len(args.b_values) == 1:
        axes = [axes]

    fig.suptitle("Spatial Snapshots", fontsize=22, x=0.40, y=0.92)

    for ax, b_val in zip(axes, args.b_values):
        fpath = os.path.join(args.data_dir, f"snapshot_L{args.L}_b{b_val:.2f}_step{args.steps}.npy")
        if os.path.exists(fpath):
            grid = np.load(fpath)
            ax.imshow(
                grid,
                cmap=cmap,
                vmin=0,
                vmax=7,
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
    fig.tight_layout(rect=[0, 0, 0.78, 0.90])
    save_figure(fig, "figA8_spatial_snapshots_4type", args.output_dir)


if __name__ == "__main__":
    main()
