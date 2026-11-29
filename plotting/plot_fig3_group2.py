"""
Plotting script for Paper Fig. 3 (Section 4.3):
  - Fig. 3(a): Average Cooperation Rate <f_C> of Self-Interested (C < 0.5) vs Other-Regarding (C >= 0.5)
  - Fig. 3(b): Average Segregation Index <S> of Self-Interested vs Other-Regarding
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from plotting.style import apply_paper_style, load_processed_df, save_figure, COLOR2


def main():
    parser = argparse.ArgumentParser(description="Plot Paper Fig. 3 (2 cultural weight groups).")
    parser.add_argument("--data_file", type=str, default="results/fig3_group2_scan/processed_steady_state.pkl")
    parser.add_argument("--output_dir", type=str, default="figures/fig3")
    parser.add_argument("--target_L", type=int, default=50)
    args = parser.parse_args()

    apply_paper_style()
    df = load_processed_df(args.data_file)
    if df.empty:
        print("Empty DataFrame; nothing to plot.")
        return

    df_L = df[df["L"] == args.target_L]
    if df_L.empty:
        available = sorted(df["L"].unique().tolist())
        print(f"Warning: L={args.target_L} not found (available: {available}). Using L={available[0]}.")
        args.target_L = available[0]
        df_L = df[df["L"] == args.target_L]

    grouped = df_L.groupby("b").agg(
        mean_coop_A=("avg_CooperationRate_A", "mean"),
        sem_coop_A=("avg_CooperationRate_A", "sem"),
        mean_coop_B=("avg_CooperationRate_B", "mean"),
        sem_coop_B=("avg_CooperationRate_B", "sem"),
        mean_seg_A=("avg_SegregationIndex_A", "mean"),
        sem_seg_A=("avg_SegregationIndex_A", "sem"),
        mean_seg_B=("avg_SegregationIndex_B", "mean"),
        sem_seg_B=("avg_SegregationIndex_B", "sem"),
    ).reset_index().sort_values("b")

    # Fig. 3(a): Cooperation rate
    fig, ax = plt.subplots(figsize=(6, 5))
    for mean_col, sem_col, fmt, color, label in [
        ("mean_coop_A", "sem_coop_A", "o-", COLOR2[0], "Self-Interested"),
        ("mean_coop_B", "sem_coop_B", "s-", COLOR2[1], "Other-Regarding"),
    ]:
        yerr = grouped[sem_col].replace([np.inf, -np.inf], np.nan).fillna(0)
        ax.errorbar(grouped["b"], grouped[mean_col], yerr=yerr if np.any(yerr) else None,
                    fmt=fmt, capsize=3, color=color, label=label)
    ax.set_xlabel("Temptation (b)")
    ax.set_ylabel(r"Average Cooperation Rate $\langle f_C \rangle$")
    ax.legend(loc="best")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(grouped["b"].min(), grouped["b"].max())
    fig.tight_layout()
    save_figure(fig, f"fig3a_group2_coop_rate_vs_b_L{int(args.target_L)}", args.output_dir)

    # Fig. 3(b): Segregation index
    fig, ax = plt.subplots(figsize=(6, 5))
    for mean_col, sem_col, fmt, color, label in [
        ("mean_seg_A", "sem_seg_A", "o-", COLOR2[0], "Self-Interested"),
        ("mean_seg_B", "sem_seg_B", "s-", COLOR2[1], "Other-Regarding"),
    ]:
        yerr = grouped[sem_col].replace([np.inf, -np.inf], np.nan).fillna(0)
        ax.errorbar(grouped["b"], grouped[mean_col], yerr=yerr if np.any(yerr) else None,
                    fmt=fmt, capsize=3, color=color, label=label)
    ax.set_xlabel("Temptation (b)")
    ax.set_ylabel(r"Average Segregation Index $\langle S \rangle$")
    ax.legend(loc="best")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(grouped["b"].min(), grouped["b"].max())
    fig.tight_layout()
    save_figure(fig, f"fig3b_group2_seg_index_vs_b_L{int(args.target_L)}", args.output_dir)


if __name__ == "__main__":
    main()
