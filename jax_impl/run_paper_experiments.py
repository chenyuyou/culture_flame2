"""
Unified JAX experiment runner for all 8 figures of Chaos, Solitons & Fractals 199 (2025) 116796.

Produces the exact same `.pkl` and `.npy` files expected by `plotting/*.py`:
  - fig1_2_6 : Sec. 4.1, 4.2, 4.6 (L x b scan -> Figs. 1, 2, 6, and also covers Fig. 3)
  - fig3     : Sec. 4.3 (2 cultural groups, L=50)
  - fig4     : Sec. 4.4 ((b, K_C) phase diagrams, L=50)
  - fig5     : Sec. 4.5 (2-type spatial snapshots, L=50, b in {1.2, 1.8, 7.0})
  - figA7    : Appendix A.1 (4 cultural groups, L=50)
  - figA8    : Appendix A.2 (4-type spatial snapshots, L=50, b in {1.2, 1.8, 7.0})
"""

import argparse
import os
import sys
import time
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from jax_impl.core import (
    DEFAULT_PARAMS,
    run_ensemble_combo,
    build_combo_dataframe,
    save_processed_pickle,
    run_single_snapshot_jax,
)


def default_b_values():
    part1 = np.round(np.arange(1.1, 3.6 + 1e-9, 0.1), 4)
    part2 = np.round(np.arange(3.7, 8.7 + 1e-9, 0.5), 4)
    return np.unique(np.concatenate([part1, part2])).tolist()


def run_fig1_2_6(out_root, L_values, b_values, steps, num_runs, window, seed):
    t0 = time.time()
    out_dir = os.path.join(out_root, "fig1_2_6_main_scan")
    dfs = []
    for L in L_values:
        for b in b_values:
            params = dict(DEFAULT_PARAMS, L=L, b=b, steps=steps, num_runs=num_runs,
                          steady_state_window=window, seed=seed)
            arr = run_ensemble_combo(params, group_mode="2group")
            dfs.append(build_combo_dataframe(arr, params, group_mode="2group"))
    save_processed_pickle(dfs, os.path.join(out_dir, "processed_steady_state.pkl"))
    print(f"[JAX fig1_2_6] {len(L_values)} L x {len(b_values)} b x {num_runs} runs x {steps} steps -> {time.time() - t0:.2f}s")


def run_fig3(out_root, L, b_values, steps, num_runs, window, seed):
    t0 = time.time()
    out_dir = os.path.join(out_root, "fig3_group2_scan")
    dfs = []
    for b in b_values:
        params = dict(DEFAULT_PARAMS, L=L, b=b, steps=steps, num_runs=num_runs,
                      steady_state_window=window, seed=seed)
        arr = run_ensemble_combo(params, group_mode="2group")
        dfs.append(build_combo_dataframe(arr, params, group_mode="2group"))
    save_processed_pickle(dfs, os.path.join(out_dir, "processed_steady_state.pkl"))
    print(f"[JAX fig3] L={L}, {len(b_values)} b x {num_runs} runs x {steps} steps -> {time.time() - t0:.2f}s")


def run_fig4(out_root, L, b_values, kc_values, steps, num_runs, window, seed):
    t0 = time.time()
    out_dir = os.path.join(out_root, "fig4_phase_diagram")
    dfs = []
    for b in b_values:
        for kc in kc_values:
            params = dict(DEFAULT_PARAMS, L=L, b=b, K_C=kc, steps=steps, num_runs=num_runs,
                          steady_state_window=window, seed=seed)
            arr = run_ensemble_combo(params, group_mode="2group")
            dfs.append(build_combo_dataframe(arr, params, group_mode="2group"))
    save_processed_pickle(dfs, os.path.join(out_dir, "processed_steady_state.pkl"))
    print(f"[JAX fig4] L={L}, {len(b_values)} b x {len(kc_values)} K_C x {num_runs} runs x {steps} steps -> {time.time() - t0:.2f}s")


def run_fig5(out_root, L, b_values, steps, seed):
    t0 = time.time()
    out_dir = os.path.join(out_root, "fig5_snapshots_2type")
    os.makedirs(out_dir, exist_ok=True)
    for b in b_values:
        params = dict(DEFAULT_PARAMS, L=L, b=b, seed=seed)
        grid = run_single_snapshot_jax(params, num_steps=steps, group_mode="2group")
        np.save(os.path.join(out_dir, f"snapshot_L{L}_b{b:.2f}_step{steps}.npy"), grid)
    print(f"[JAX fig5] L={L}, b={b_values}, steps={steps} -> {time.time() - t0:.2f}s")


def run_figA7(out_root, L, b_values, steps, num_runs, window, seed):
    t0 = time.time()
    out_dir = os.path.join(out_root, "figA7_group4_scan")
    dfs = []
    for b in b_values:
        params = dict(DEFAULT_PARAMS, L=L, b=b, steps=steps, num_runs=num_runs,
                      steady_state_window=window, seed=seed)
        arr = run_ensemble_combo(params, group_mode="4group")
        dfs.append(build_combo_dataframe(arr, params, group_mode="4group"))
    save_processed_pickle(dfs, os.path.join(out_dir, "processed_steady_state.pkl"))
    print(f"[JAX figA7] L={L}, {len(b_values)} b x {num_runs} runs x {steps} steps -> {time.time() - t0:.2f}s")


def run_figA8(out_root, L, b_values, steps, seed):
    t0 = time.time()
    out_dir = os.path.join(out_root, "figA8_snapshots_4type")
    os.makedirs(out_dir, exist_ok=True)
    for b in b_values:
        params = dict(DEFAULT_PARAMS, L=L, b=b, seed=seed)
        grid = run_single_snapshot_jax(params, num_steps=steps, group_mode="4group")
        np.save(os.path.join(out_dir, f"snapshot_L{L}_b{b:.2f}_step{steps}.npy"), grid)
    print(f"[JAX figA8] L={L}, b={b_values}, steps={steps} -> {time.time() - t0:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="Run Chaos 2025 paper experiments using JAX on GPU.")
    parser.add_argument(
        "--exp",
        type=str,
        default="all",
        choices=["all", "fig1_2_6", "fig3", "fig4", "fig5", "figA7", "figA8"],
    )
    parser.add_argument("--out_root", type=str, default="results")
    parser.add_argument("--fast", action="store_true", help="Use smaller grid/run defaults for quick preview.")
    parser.add_argument("--L_values", type=int, nargs="+", default=None)
    parser.add_argument("--L_single", type=int, default=50)
    parser.add_argument("--b_values", type=float, nargs="+", default=None)
    parser.add_argument("--b_pd", type=float, nargs="+", default=None)
    parser.add_argument("--kc_values", type=float, nargs="+", default=None)
    parser.add_argument("--b_snap", type=float, nargs="+", default=[1.2, 1.8, 7.0])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--snap_steps", type=int, default=1000)
    parser.add_argument("--num_runs", type=int, default=None)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    L_values = args.L_values if args.L_values is not None else ([10, 50, 100] if args.fast else [10, 50, 100, 200])
    steps = args.steps if args.steps is not None else (2000 if args.fast else DEFAULT_PARAMS["steps"])
    num_runs = args.num_runs if args.num_runs is not None else (200 if args.fast else DEFAULT_PARAMS["num_runs"])
    window = args.window if args.window is not None else (500 if args.fast else DEFAULT_PARAMS["steady_state_window"])

    b_vals = args.b_values if args.b_values is not None else default_b_values()
    if args.b_pd is not None:
        b_pd = args.b_pd
    elif args.fast:
        b_pd = np.round(np.arange(1.1, 8.6 + 1e-9, 0.5), 4).tolist()
    else:
        b_pd = np.round(np.arange(1.1, 8.6 + 1e-9, 0.25), 4).tolist()

    if args.kc_values is not None:
        kc_vals = args.kc_values
    elif args.fast:
        kc_vals = np.geomspace(0.001, 1.0, num=16).tolist()
    else:
        kc_vals = np.geomspace(0.0001, 1.0, num=30).tolist()

    exps = ["fig1_2_6", "fig3", "fig4", "fig5", "figA7", "figA8"] if args.exp == "all" else [args.exp]
    t_total = time.time()
    for exp in exps:
        if exp == "fig1_2_6":
            run_fig1_2_6(args.out_root, L_values, b_vals, steps, num_runs, window, args.seed)
        elif exp == "fig3":
            run_fig3(args.out_root, args.L_single, b_vals, steps, num_runs, window, args.seed)
        elif exp == "fig4":
            run_fig4(args.out_root, args.L_single, b_pd, kc_vals, steps, num_runs, window, args.seed)
        elif exp == "fig5":
            run_fig5(args.out_root, args.L_single, args.b_snap, args.snap_steps, args.seed)
        elif exp == "figA7":
            run_figA7(args.out_root, args.L_single, b_vals, steps, num_runs, window, args.seed)
        elif exp == "figA8":
            run_figA8(args.out_root, args.L_single, args.b_snap, args.snap_steps, args.seed)

    print(f"\nAll requested JAX experiments completed in {time.time() - t_total:.2f}s.")


if __name__ == "__main__":
    main()
