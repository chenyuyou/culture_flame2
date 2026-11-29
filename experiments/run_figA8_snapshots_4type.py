"""
Experiment for Paper Appendix A.2 (Fig. A.8):
Steady-state spatial snapshots (4 cultural groups x 2 strategies = 8 states)
for L = 50 at b in {1.2, 1.8, 7.0}, implemented with pyflamegpu.
"""

import argparse
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.model import DEFAULT_PARAMS, run_single_snapshot


def main():
    parser = argparse.ArgumentParser(description="Run 4-type spatial snapshots for Fig. A.8 (pyflamegpu).")
    parser.add_argument("--output_dir", type=str, default="results/figA8_snapshots_4type")
    parser.add_argument("--L", type=int, default=50)
    parser.add_argument("--b_values", type=float, nargs="+", default=[1.2, 1.8, 7.0])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--K", type=float, default=DEFAULT_PARAMS["K"])
    parser.add_argument("--K_C", type=float, default=DEFAULT_PARAMS["K_C"])
    parser.add_argument("--p_update_C", type=float, default=DEFAULT_PARAMS["p_update_C"])
    parser.add_argument("--p_mut_strategy", type=float, default=DEFAULT_PARAMS["p_mut_strategy"])
    parser.add_argument("--p_mut_culture", type=float, default=DEFAULT_PARAMS["p_mut_culture"])
    parser.add_argument("--C_dist", type=str, default="uniform", choices=["uniform", "bimodal", "normal", "fixed"])
    parser.add_argument("--mu", type=float, default=0.5)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for b_val in args.b_values:
        print(f"\n--- Running 4-type snapshot (pyflamegpu) for L={args.L}, b={b_val:.2f}, steps={args.steps} ---")
        params = dict(DEFAULT_PARAMS)
        params.update({
            "L": args.L,
            "b": b_val,
            "K": args.K,
            "K_C": args.K_C,
            "p_update_C": args.p_update_C,
            "p_mut_strategy": args.p_mut_strategy,
            "p_mut_culture": args.p_mut_culture,
            "C_dist": args.C_dist,
            "mu": args.mu,
            "sigma": args.sigma,
            "seed": args.seed,
        })

        grid_states, model_df = run_single_snapshot(params, num_steps=args.steps, group_mode="4group")

        snap_path = os.path.join(args.output_dir, f"snapshot_L{args.L}_b{b_val:.2f}_step{args.steps}.npy")
        csv_path = os.path.join(args.output_dir, f"model_data_L{args.L}_b{b_val:.2f}_step{args.steps}.csv")
        np.save(snap_path, grid_states)
        model_df.to_csv(csv_path, index_label="Step")
        print(f"Saved snapshot -> {snap_path}")
        print(f"Saved metrics  -> {csv_path}")


if __name__ == "__main__":
    main()
