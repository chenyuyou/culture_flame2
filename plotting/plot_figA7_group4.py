"""
Plotting script for Paper Fig. A.7 (Appendix A.1):
  - Fig. A.7(a): Average Cooperation Rate <f_C> for 4 cultural weight groups (SSI, WSI, WOR, SOR)
  - Fig. A.7(b): Average Cultural Segregation Index <S> for 4 cultural weight groups
"""

import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from plotting.style import apply_paper_style, load_processed_df, save_figure, COLOR4

GROUPS = [
    (1, "o-", COLOR4[0], r"$0 \leq C < 0.25$"),
    (2, "s-", COLOR4[1], r"$0.25 \leq C < 0.5$"),
    (3, "^-", COLOR4[2], r"$0.5 \leq C < 0.75$"),
    (4, "D-", COLOR4[3], r"$0.75 \leq C \leq 1$"),
]


def main():
    parser = argparse.ArgumentParser(description="Plot Paper Fig. A.7 (4 cultural weight groups).")
    parser.add_argument("--data_file", type=str, default="results/figA7_group4_scan/processed_steady_state.pkl")
    parser.add_argument("--output_dir", type=str, default="figures/figA7")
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

    agg_spec = {}
    for idx, _, _, _ in GROUPS:
        agg_spec[f"mean_coop_{idx}"] = (f"avg_CooperationRate_type_{idx}", "mean")
        agg_spec[f"sem_coop_{idx}"] = (f"avg_CooperationRate_type_{idx}", "sem")
        agg_spec[f"mean_seg_{idx}"] = (f"avg_SegregationIndex_type_{idx}", "mean")
        agg_spec[f"sem_seg_{idx}"] = (f"avg_SegregationIndex_type_{idx}", "sem")

    grouped = df_L.groupby("b").agg(**agg_spec).reset_index().sort_values("b")

    # Fig. A.7(a): Cooperation rate
    fig, ax = plt.subplots(figsize=(6, 5))
    for idx, fmt, color, label in GROUPS:
        yerr = grouped[f"sem_coop_{idx}"].replace([np.inf, -np.inf], np.nan).fillna(0)
        ax.errorbar(grouped["b"], grouped[f"mean_coop_{idx}"], yerr=yerr if np.any(yerr) else None,
                    fmt=fmt, capsize=3, color=color, label=label)
    ax.set_xlabel("Temptation (b)")
    ax.set_ylabel(r"Average Cooperation Rate $\langle f_C \rangle$")
    ax.legend(loc="best")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(grouped["b"].min(), grouped["b"].max())
    fig.tight_layout()
    save_figure(fig, f"figA7a_group4_coop_rate_vs_b_L{int(args.target_L)}", args.output_dir)

    # Fig. A.7(b): Segregation index
    fig, ax = plt.subplots(figsize=(6, 5))
    for idx, fmt, color, label in GROUPS:
        yerr = grouped[f"sem_seg_{idx}"].replace([np.inf, -np.inf], np.nan).fillna(0)
        ax.errorbar(grouped["b"], grouped[f"mean_seg_{idx}"], yerr=yerr if np.any(yerr) else None,
                    fmt=fmt, capsize=3, color=color, label=label)
    ax.set_xlabel("Temptation (b)")
    ax.set_ylabel(r"Average Segregation Index $\langle S \rangle$")
    ax.legend(loc="best")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(grouped["b"].min(), grouped["b"].max())
    fig.tight_layout()
    save_figure(fig, f"figA7b_group4_seg_index_vs_b_L{int(args.target_L)}", args.output_dir)


if __name__ == "__main__":
    main()
