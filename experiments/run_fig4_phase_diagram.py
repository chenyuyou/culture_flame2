"""
Experiment for Paper Section 4.4 (Fig. 4):
Steady-state spatial structure phase diagrams on the (b, K_C) plane for L = 50.
"""

import argparse
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.model import DEFAULT_PARAMS
from src.ensemble_runner import run_parameter_sweep
from src.log_processor import process_logs


def main():
    parser = argparse.ArgumentParser(description="Run (b, K_C) phase diagram scan for Fig. 4.")
    parser.add_argument("--output_dir", type=str, default="results/fig4_phase_diagram")
    parser.add_argument("--L", type=int, default=50)
    parser.add_argument("--b_values", type=float, nargs="+", default=None)
    parser.add_argument("--KC_values", type=float, nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=DEFAULT_PARAMS["steps"])
    parser.add_argument("--num_runs", type=int, default=DEFAULT_PARAMS["num_runs"])
    parser.add_argument("--steady_state_window", type=int, default=DEFAULT_PARAMS["steady_state_window"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--skip_process", action="store_true")
    args = parser.parse_args()

    base_params = dict(DEFAULT_PARAMS)
    base_params.update({
        "L": args.L,
        "steps": args.steps,
        "num_runs": args.num_runs,
        "steady_state_window": args.steady_state_window,
        "seed": args.seed,
    })

    b_vals = args.b_values if args.b_values is not None else np.round(np.arange(1.1, 8.6 + 1e-9, 0.25), 4).tolist()
    kc_vals = args.KC_values if args.KC_values is not None else np.geomspace(0.0001, 1.0, num=30).tolist()

    sweep_config = {
        "b": b_vals,
        "K_C": kc_vals,
    }

    run_parameter_sweep(base_params, sweep_config, args.output_dir, group_mode="2group", device_id=args.device)
    if not args.skip_process:
        process_logs(args.output_dir, steady_state_window=args.steady_state_window)


if __name__ == "__main__":
    main()
