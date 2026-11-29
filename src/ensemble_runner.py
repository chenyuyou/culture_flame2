"""
Generic FLAME GPU 2 CUDAEnsemble parameter-sweep runner.
"""

import itertools
import json
import os
import time
import traceback
import numpy as np
import pyflamegpu
from tqdm import tqdm

from .model import build_model


GLOBAL_LOG_PROPERTIES = [
    "coop_rate",
    "defection_rate",
    "std_coop_rate",
    "std_defection_rate",
    "avg_C",
    "std_C",
    "segregation_index_strategy",
    "segregation_index_type",
    "boundary_fraction",
    "boundary_coop_rate",
    "bulk_coop_rate",
]

GROUP2_LOG_PROPERTIES = [
    "coop_rate_A",
    "coop_rate_B",
    "segregation_index_type_A",
    "segregation_index_type_B",
]

GROUP4_LOG_PROPERTIES = [
    "coop_rate_type_1",
    "coop_rate_type_2",
    "coop_rate_type_3",
    "coop_rate_type_4",
    "segregation_index_type_1",
    "segregation_index_type_2",
    "segregation_index_type_3",
    "segregation_index_type_4",
]


def _format_val(val):
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.4f}".replace(".", "p").replace("-", "m")
    return str(val).replace(".", "p").replace("-", "m")


def _define_logs(model, group_mode="2group"):
    log_cfg = pyflamegpu.StepLoggingConfig(model)
    log_cfg.setFrequency(1)
    for prop in GLOBAL_LOG_PROPERTIES:
        log_cfg.logEnvironment(prop)
    if group_mode == "2group":
        for prop in GROUP2_LOG_PROPERTIES:
            log_cfg.logEnvironment(prop)
    elif group_mode == "4group":
        for prop in GROUP4_LOG_PROPERTIES:
            log_cfg.logEnvironment(prop)
    return log_cfg


def run_parameter_sweep(base_params, sweep_config, output_dir, group_mode="2group", device_id=0):
    """
    Runs a CUDAEnsemble sweep over the Cartesian product of sweep_config.

    Parameters
    ----------
    base_params : dict
        Base simulation parameters (L, b, K, K_C, p_update_C, p_mut_strategy,
        p_mut_culture, steps, num_runs, seed, etc.).
    sweep_config : dict[str, iterable]
        Mapping of parameter name -> list/array of values to sweep.
    output_dir : str
        Base output directory; each parameter combination gets its own subdirectory.
    group_mode : {"2group", "4group"}
        Cultural group classification used in local metrics & logging.
    device_id : int
        CUDA GPU device index.
    """
    os.makedirs(output_dir, exist_ok=True)
    param_names = list(sweep_config.keys())
    param_values = [list(v) for v in sweep_config.values()]
    combinations = list(itertools.product(*param_values))

    print(f"Starting FLAME GPU 2 sweep ({group_mode}): {len(combinations)} parameter combinations")
    print(f"Swept parameters: {param_names} | Output: {output_dir}")
    t0 = time.time()

    for combo in tqdm(combinations, desc="Parameter Sweep"):
        current_params = dict(base_params)
        swept_dict = {}
        subdir_parts = []
        for name, val in zip(param_names, combo):
            py_val = int(val) if name == "L" else (float(val) if isinstance(val, (float, np.floating)) else val)
            current_params[name] = py_val
            swept_dict[name] = py_val
            subdir_parts.append(f"{name}{_format_val(py_val)}")

        combo_dir = os.path.join(output_dir, "_".join(subdir_parts))
        os.makedirs(combo_dir, exist_ok=True)

        # Persist exact parameter values for lossless log processing
        serializable_params = {
            k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
            for k, v in current_params.items()
        }
        with open(os.path.join(combo_dir, "params.json"), "w", encoding="utf-8") as f:
            json.dump(serializable_params, f, indent=2)

        try:
            model, _init_fn, _step_fn = build_model(
                current_params,
                group_mode=group_mode,
                model_name=f"CulturalGame_{group_mode}",
            )
            log_cfg = _define_logs(model, group_mode=group_mode)

            num_runs = int(current_params["num_runs"])
            steps = int(current_params["steps"])
            run_plans = pyflamegpu.RunPlanVector(model, num_runs)
            run_plans.setSteps(steps)

            base_seed = current_params.get("seed", None)
            if base_seed is not None:
                for i in range(num_runs):
                    s = int(base_seed) + i + 1
                    run_plans[i].setRandomSimulationSeed(s)
                    run_plans[i].setPropertyUInt("random_seed", s)
            else:
                seed_rng = np.random.default_rng()
                for i in range(num_runs):
                    s = int(seed_rng.integers(1, 2**31 - 1))
                    run_plans[i].setRandomSimulationSeed(s)
                    run_plans[i].setPropertyUInt("random_seed", s)

            ensemble = pyflamegpu.CUDAEnsemble(model)
            ensemble.setStepLog(log_cfg)
            ensemble.Config().out_directory = combo_dir
            ensemble.Config().out_format = "json"
            ensemble.Config().timing = False
            ensemble.Config().truncate_log_files = True
            ensemble.Config().error_level = pyflamegpu.CUDAEnsembleConfig.Fast
            ensemble.Config().devices = pyflamegpu.IntSet([int(device_id)])
            ensemble.simulate(run_plans)
        except Exception as exc:
            print(f"\nError during combo {swept_dict}: {exc}")
            traceback.print_exc()

    print(f"Sweep finished in {time.time() - t0:.2f}s. Raw logs saved to: {output_dir}")
    return output_dir
