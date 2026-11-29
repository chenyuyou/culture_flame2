"""
Experiment for Paper Appendix A.1 (Fig. A.7):
Four finer-grained cultural weight groups (SSI, WSI, WOR, SOR)
scanned across temptation b at L = 50.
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


def default_b_values():
    part1 = np.round(np.arange(1.1, 3.6 + 1e-9, 0.1), 4)
    part2 = np.round(np.arange(3.7, 8.7 + 1e-9, 0.5), 4)
    return np.unique(np.concatenate([part1, part2])).tolist()


def main():
    parser = argparse.ArgumentParser(description="Run 4-group cultural scan for Fig. A.7.")
    parser.add_argument("--output_dir", type=str, default="results/figA7_group4_scan")
    parser.add_argument("--L", type=int, default=50)
    parser.add_argument("--b_values", type=float, nargs="+", default=None)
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

    sweep_config = {
        "L": [args.L],
        "b": args.b_values if args.b_values is not None else default_b_values(),
    }

    run_parameter_sweep(base_params, sweep_config, args.output_dir, group_mode="4group", device_id=args.device)
    if not args.skip_process:
        process_logs(args.output_dir, steady_state_window=args.steady_state_window)


if __name__ == "__main__":
    main()
