"""
Plotting script for Paper Fig. 4 (Section 4.4):
  - Fig. 4(a): Phase diagram of Average Cultural Segregation Index <S> on (b, K_C)
  - Fig. 4(b): Phase diagram of Average Boundary Fraction <f_bound> on (b, K_C)
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from plotting.style import apply_paper_style, load_processed_df, save_figure


def _plot_contour(df, col, cbar_label, title, filename, output_dir):
    # Properly average across all independent runs for each (b, K_C) pair
    agg = df.groupby(["b", "K_C"], as_index=False)[col].mean()
    pivot = agg.pivot(index="K_C", columns="b", values=col).sort_index().sort_index(axis=1)

    X, Y = np.meshgrid(pivot.columns.values, pivot.index.values)
    Z = pivot.values

    fig, ax = plt.subplots(figsize=(8, 6))
    cf = ax.contourf(X, Y, Z, cmap="viridis")
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label(cbar_label)

    ax.set_xlabel("b")
    ax.set_ylabel(r"$K_C$")
    ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, filename, output_dir)


def main():
    parser = argparse.ArgumentParser(description="Plot Paper Fig. 4 ((b, K_C) phase diagrams).")
    parser.add_argument("--data_file", type=str, default="results/fig4_phase_diagram/processed_steady_state.pkl")
    parser.add_argument("--output_dir", type=str, default="figures/fig4")
    args = parser.parse_args()

    apply_paper_style()
    df = load_processed_df(args.data_file)
    if df.empty:
        print("Empty DataFrame; nothing to plot.")
        return

    _plot_contour(
        df,
        col="avg_SegregationIndexType",
        cbar_label=r"Average Cultural Segregation Index $\langle S \rangle$",
        title=r"Average Cultural Segregation Index on b vs $K_C$",
        filename="fig4a_phase_diagram_segregation",
        output_dir=args.output_dir,
    )
    _plot_contour(
        df,
        col="avg_BoundaryFraction",
        cbar_label=r"Average Boundary Fraction $\langle f_{\mathrm{bound}} \rangle$",
        title=r"Average Boundary Fraction on b vs $K_C$",
        filename="fig4b_phase_diagram_boundary_fraction",
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
