"""
Plotting script for Paper Figs. 1, 2, and 6:
  - Fig. 1(a): Average Cooperation Rate <f_C> vs b across system sizes L
  - Fig. 1(b): Average Cultural Segregation Index <S> vs b across system sizes L
  - Fig. 2(a): Cooperation Rate Susceptibility chi_{f_C} vs b
  - Fig. 2(b): Segregation Index Susceptibility chi_S vs b
  - Fig. 6(a): Average Boundary Fraction <f_bound> vs b across system sizes L
  - Fig. 6(b): Boundary vs Bulk Cooperation Rate <f_C> vs b (fixed L)
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from plotting.style import apply_paper_style, load_processed_df, save_figure, COLOR4, COLOR2, MARKERS


def _plot_multi_L(df, col, ylabel, filename, output_dir, ylim=None, use_sem=True):
    grouped = df.groupby(["L", "b"]).agg(
        val=(col, "mean"),
        sem=(col, "sem"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(6, 5))
    L_values = sorted(grouped["L"].unique(), reverse=True)
    marker_sizes = np.linspace(
        plt.rcParams["lines.markersize"] * 1.4,
        plt.rcParams["lines.markersize"] * 0.85,
        max(len(L_values), 1),
    )

    for i, L_val in enumerate(L_values):
        sub = grouped[grouped["L"] == L_val].sort_values("b")
        yerr = sub["sem"].replace([np.inf, -np.inf], np.nan).fillna(0) if use_sem else None
        ax.errorbar(
            sub["b"],
            sub["val"],
            yerr=yerr if (yerr is not None and np.any(yerr)) else None,
            fmt="-",
            marker=MARKERS[i % len(MARKERS)],
            markersize=marker_sizes[i],
            capsize=3,
            color=COLOR4[i % len(COLOR4)],
            label=f"L={int(L_val)}",
        )

    ax.set_xlabel("Temptation (b)")
    ax.set_ylabel(ylabel)
    ax.legend(title="System Size (L)", loc="best")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlim(grouped["b"].min(), grouped["b"].max())
    fig.tight_layout()
    save_figure(fig, filename, output_dir)


def plot_fig6b_boundary_vs_bulk(df, output_dir, target_L=50):
    sub_L = df[df["L"] == target_L]
    if sub_L.empty:
        available = sorted(df["L"].unique().tolist())
        print(f"Warning: L={target_L} not found (available: {available}). Using L={available[0]}.")
        target_L = available[0]
        sub_L = df[df["L"] == target_L]

    grouped = sub_L.groupby("b").agg(
        mean_bound=("avg_BoundaryCoopRate", "mean"),
        sem_bound=("avg_BoundaryCoopRate", "sem"),
        mean_bulk=("avg_BulkCoopRate", "mean"),
        sem_bulk=("avg_BulkCoopRate", "sem"),
    ).reset_index().sort_values("b")

    fig, ax = plt.subplots(figsize=(6, 5))
    yerr_bound = grouped["sem_bound"].replace([np.inf, -np.inf], np.nan).fillna(0)
    yerr_bulk = grouped["sem_bulk"].replace([np.inf, -np.inf], np.nan).fillna(0)

    ax.errorbar(
        grouped["b"], grouped["mean_bound"],
        yerr=yerr_bound if np.any(yerr_bound) else None,
        fmt="o-", capsize=3, color=COLOR2[0], label="Boundary",
    )
    ax.errorbar(
        grouped["b"], grouped["mean_bulk"],
        yerr=yerr_bulk if np.any(yerr_bulk) else None,
        fmt="s-", capsize=3, color=COLOR2[1], label="Bulk",
    )

    ax.set_xlabel("Temptation (b)")
    ax.set_ylabel(r"Average Cooperation Rate $\langle f_C \rangle$")
    ax.legend(loc="best")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(grouped["b"].min(), grouped["b"].max())
    fig.tight_layout()
    save_figure(fig, f"fig6b_boundary_vs_bulk_coop_L{int(target_L)}", output_dir)


def main():
    parser = argparse.ArgumentParser(description="Plot Paper Figs. 1, 2, and 6.")
    parser.add_argument("--data_file", type=str, default="results/fig1_2_6_main_scan/processed_steady_state.pkl")
    parser.add_argument("--output_dir", type=str, default="figures/fig1_2_6")
    parser.add_argument("--target_L", type=int, default=50, help="System size L for Fig. 6(b).")
    args = parser.parse_args()

    apply_paper_style()
    df = load_processed_df(args.data_file)
    if df.empty:
        print("Empty DataFrame; nothing to plot.")
        return

    # Fig. 1
    _plot_multi_L(df, "avg_CooperationRate", r"Average Cooperation Rate $\langle f_C \rangle$",
                  "fig1a_cooperation_rate_vs_b", args.output_dir, ylim=(0, 1.05))
    _plot_multi_L(df, "avg_SegregationIndexType", r"Average Segregation Index $\langle S \rangle$",
                  "fig1b_segregation_index_vs_b", args.output_dir, ylim=(0, 1.05))

    # Fig. 2
    _plot_multi_L(df, "chi_CooperationRate", r"Susceptibility $\chi_{f_C}$",
                  "fig2a_susceptibility_cooperation_vs_b", args.output_dir, use_sem=False)
    _plot_multi_L(df, "chi_SegregationIndexType", r"Susceptibility $\chi_S$",
                  "fig2b_susceptibility_segregation_vs_b", args.output_dir, use_sem=False)

    # Fig. 6
    _plot_multi_L(df, "avg_BoundaryFraction", r"Boundary Fraction $\langle f_{\mathrm{bound}} \rangle$",
                  "fig6a_boundary_fraction_vs_b", args.output_dir, ylim=(0, 1.05))
    plot_fig6b_boundary_vs_bulk(df, args.output_dir, target_L=args.target_L)


if __name__ == "__main__":
    main()
