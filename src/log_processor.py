"""
Unified post-processing for FLAME GPU 2 JSON ensemble logs.

Computes per-run steady-state means over the final `steady_state_window` steps,
ensemble SEM across independent runs, and susceptibility:
    chi_O = N * Var(O),   where N = L^2  (Paper Eq. 5).
"""

import argparse
import json
import os
import pickle
import re
import numpy as np
import pandas as pd
from tqdm import tqdm


METRIC_MAP = {
    # Global observables
    "coop_rate": "CooperationRate",
    "avg_C": "AverageCulture",
    "segregation_index_strategy": "SegregationIndexStrategy",
    "segregation_index_type": "SegregationIndexType",
    "boundary_fraction": "BoundaryFraction",
    "boundary_coop_rate": "BoundaryCoopRate",
    "bulk_coop_rate": "BulkCoopRate",
    # 2-group observables (Main text Fig. 3)
    "coop_rate_A": "CooperationRate_A",
    "coop_rate_B": "CooperationRate_B",
    "segregation_index_type_A": "SegregationIndex_A",
    "segregation_index_type_B": "SegregationIndex_B",
    # 4-group observables (Appendix Fig. A.7)
    "coop_rate_type_1": "CooperationRate_type_1",
    "coop_rate_type_2": "CooperationRate_type_2",
    "coop_rate_type_3": "CooperationRate_type_3",
    "coop_rate_type_4": "CooperationRate_type_4",
    "segregation_index_type_1": "SegregationIndex_type_1",
    "segregation_index_type_2": "SegregationIndex_type_2",
    "segregation_index_type_3": "SegregationIndex_type_3",
    "segregation_index_type_4": "SegregationIndex_type_4",
}

_PARAM_TYPES = {
    "L": int,
    "b": float,
    "K": float,
    "K_C": float,
    "p_update_C": float,
    "p_mut_culture": float,
    "p_mut_strategy": float,
    "mu": float,
    "sigma": float,
}
_PARAM_REGEX = re.compile(
    r"(" + "|".join(re.escape(k) for k in sorted(_PARAM_TYPES.keys(), key=len, reverse=True))
    + r")((?:-?\d+)(?:p\d+)?)"
)


def _load_combo_params(combo_dir, subdir_name):
    params_path = os.path.join(combo_dir, "params.json")
    if os.path.exists(params_path):
        with open(params_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # Fallback: parse parameters from legacy directory names
    parsed = {}
    for key, val_str in _PARAM_REGEX.findall(subdir_name):
        cleaned = val_str.replace("p", ".").replace("m", "-")
        try:
            parsed[key] = _PARAM_TYPES[key](cleaned)
        except ValueError:
            pass
    return parsed


def process_logs(log_dir, steady_state_window=1000, output_file=None):
    """
    Aggregates FLAME GPU 2 JSON logs under `log_dir` into a tidy DataFrame
    with per-run steady-state means, ensemble SEM, and susceptibility chi.
    """
    subdirs = sorted(
        d for d in os.listdir(log_dir) if os.path.isdir(os.path.join(log_dir, d))
    )
    if not subdirs:
        raise FileNotFoundError(f"No parameter subdirectories found in {log_dir}")

    all_dfs = []
    for subdir in tqdm(subdirs, desc="Processing logs"):
        combo_dir = os.path.join(log_dir, subdir)
        fixed_params = _load_combo_params(combo_dir, subdir)

        json_files = [
            f for f in os.listdir(combo_dir)
            if f.endswith(".json") and f != "params.json"
        ]
        try:
            json_files.sort(key=lambda fn: int(os.path.splitext(fn)[0]))
        except ValueError:
            json_files.sort()

        if not json_files:
            continue

        run_rows = []
        per_metric_means = {k: [] for k in METRIC_MAP}

        for run_id, fname in enumerate(json_files):
            fpath = os.path.join(combo_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as exc:
                print(f"Warning: failed to read {fpath}: {exc}")
                continue

            steps = data.get("steps", [])
            if not steps:
                continue

            env_records = [s.get("env") or s.get("environment") or {} for s in steps]
            log_df = pd.DataFrame(env_records)
            if log_df.empty:
                continue

            win = min(int(steady_state_window), len(log_df))
            steady_df = log_df.iloc[-win:]

            row = dict(fixed_params)
            row["run_id"] = run_id
            row["steps"] = len(log_df)
            row["steady_state_window"] = win
            row["param_set_id"] = subdir

            for log_key, out_base in METRIC_MAP.items():
                if log_key in steady_df.columns:
                    val = float(steady_df[log_key].mean())
                    row[f"avg_{out_base}"] = val
                    per_metric_means[log_key].append(val)

            run_rows.append(row)

        if not run_rows:
            continue

        combo_df = pd.DataFrame(run_rows)
        L = fixed_params.get("L", np.nan)
        N = float(L * L) if pd.notna(L) and L > 0 else np.nan

        for log_key, out_base in METRIC_MAP.items():
            vals = per_metric_means[log_key]
            if not vals:
                continue
            if len(vals) > 1:
                combo_df[f"sem_{out_base}"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
                combo_df[f"chi_{out_base}"] = float(N * np.var(vals, ddof=1)) if pd.notna(N) else np.nan
            else:
                combo_df[f"sem_{out_base}"] = 0.0
                combo_df[f"chi_{out_base}"] = 0.0

        all_dfs.append(combo_df)

    combined = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    if output_file is None:
        output_file = os.path.join(log_dir, "processed_steady_state.pkl")
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "wb") as f:
        pickle.dump(combined, f)

    print(f"Processed {len(combined)} run rows across {len(all_dfs)} parameter combinations -> {output_file}")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process FLAME GPU 2 JSON logs into steady-state pickle.")
    parser.add_argument("--log_dir", type=str, required=True, help="Directory containing raw FLAME GPU 2 logs.")
    parser.add_argument("--steady_state_window", type=int, default=1000, help="Final steps to average over.")
    parser.add_argument("--output_file", type=str, default=None, help="Output .pkl path.")
    args = parser.parse_args()

    process_logs(args.log_dir, steady_state_window=args.steady_state_window, output_file=args.output_file)
