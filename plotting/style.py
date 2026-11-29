"""Shared publication plotting style and I/O helpers."""

import os
import pickle
import matplotlib.pyplot as plt

MARKERS = ["o", "s", "^", "D", "v", ">", "<", "p", "*"]
COLOR4 = ["#003f5c", "#7a5195", "#ef5675", "#ffa600"]
COLOR2 = ["#488f31", "#de425b"]


def apply_paper_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 12,
        "axes.labelsize": 14,
        "legend.fontsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.titlesize": 16,
        "lines.linewidth": 1.5,
        "lines.markersize": 6,
        "lines.markeredgewidth": 0.5,
        "axes.linewidth": 1.0,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        "figure.dpi": 300,
    })


def load_processed_df(filepath):
    with open(filepath, "rb") as f:
        df = pickle.load(f)
    print(f"Loaded {filepath} (shape={df.shape})")
    return df


def save_figure(fig, name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    png_path = os.path.join(output_dir, f"{name}.png")
    pdf_path = os.path.join(output_dir, f"{name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}")
