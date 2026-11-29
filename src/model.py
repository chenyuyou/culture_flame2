"""
FLAME GPU 2 model builder and single-run snapshot helper.
"""

import numpy as np
import pandas as pd
import pyflamegpu

from .cuda_kernels import (
    OUTPUT_STATE_FUNC,
    CALCULATE_UTILITY_FUNC,
    CALCULATE_LOCAL_METRICS_2GROUP_FUNC,
    CALCULATE_LOCAL_METRICS_4GROUP_FUNC,
    DECIDE_UPDATES_FUNC,
    MUTATE_FUNC,
    ADVANCE_FUNC,
)
from .host_functions import InitFunction, StepFunction


# Paper Section 3 baseline parameters
DEFAULT_PARAMS = {
    "L": 50,
    "initial_coop_ratio": 0.5,
    "b": 1.5,
    "K": 0.1,
    "K_C": 0.1,
    "p_update_C": 0.1,
    "p_mut_strategy": 0.001,
    "p_mut_culture": 0.001,
    "C_dist": "uniform",
    "mu": 0.5,
    "sigma": 0.1,
    "steps": 10000,
    "num_runs": 1000,
    "steady_state_window": 1000,
    "seed": None,
}


def build_model(params, group_mode="2group", history=None, model_name="CulturalGame"):
    """
    Constructs the FLAME GPU 2 ModelDescription along with its host functions.
    Returns (model, init_fn, step_fn) so callers keep strong references to host functions.
    """
    if group_mode not in ("2group", "4group"):
        raise ValueError(f"Unsupported group_mode: {group_mode!r}. Use '2group' or '4group'.")

    L = int(params["L"])
    model = pyflamegpu.ModelDescription(model_name)

    # --- Environment ---
    env = model.Environment()
    env.newPropertyFloat("b", float(params["b"]))
    env.newPropertyFloat("K", float(params["K"]))
    env.newPropertyFloat("K_C", float(params["K_C"]))
    env.newPropertyFloat("p_update_C", float(params["p_update_C"]))
    env.newPropertyFloat("p_mut_culture", float(params["p_mut_culture"]))
    env.newPropertyFloat("p_mut_strategy", float(params["p_mut_strategy"]))
    env.newMacroPropertyFloat("payoff", 2, 2)
    env.newPropertyUInt("GRID_DIM_L", L)
    env.newPropertyUInt("agent_count", L * L)
    env.newPropertyUInt("random_seed", 0)

    # Global reporting properties
    env.newPropertyFloat("coop_rate", 0.0)
    env.newPropertyFloat("defection_rate", 0.0)
    env.newPropertyFloat("std_coop_rate", 0.0)
    env.newPropertyFloat("std_defection_rate", 0.0)
    env.newPropertyFloat("avg_C", 0.5)
    env.newPropertyFloat("std_C", 0.0)
    env.newPropertyFloat("segregation_index_strategy", 0.0)
    env.newPropertyFloat("segregation_index_type", 0.0)
    env.newPropertyFloat("boundary_fraction", 0.0)
    env.newPropertyFloat("boundary_coop_rate", 0.0)
    env.newPropertyFloat("bulk_coop_rate", 0.0)

    if group_mode == "2group":
        for suffix in ("A", "B"):
            env.newPropertyFloat(f"coop_rate_{suffix}", 0.0)
            env.newPropertyFloat(f"segregation_index_type_{suffix}", 0.0)
    else:
        for idx in (1, 2, 3, 4):
            env.newPropertyFloat(f"coop_rate_type_{idx}", 0.0)
            env.newPropertyFloat(f"segregation_index_type_{idx}", 0.0)

    # --- Messages (MessageArray2D) ---
    msg_state = model.newMessageArray2D("agent_state_message")
    msg_state.newVariableID("id")
    msg_state.newVariableUInt("strategy")
    msg_state.newVariableFloat("C")
    msg_state.setDimensions(L, L)

    msg_utility = model.newMessageArray2D("utility_message")
    msg_utility.newVariableID("id")
    msg_utility.newVariableFloat("utility")
    msg_utility.newVariableUInt("strategy")
    msg_utility.newVariableFloat("C")
    msg_utility.setDimensions(L, L)

    # --- Agent ---
    agent = model.newAgent("CulturalAgent")
    agent.newVariableInt("ix")
    agent.newVariableInt("iy")
    agent.newVariableUInt("strategy")
    agent.newVariableFloat("C")
    agent.newVariableUInt("next_strategy")
    agent.newVariableFloat("next_C")
    agent.newVariableFloat("current_utility", 0.0)

    agent.newVariableUInt("same_strategy_neighbors", 0)
    agent.newVariableUInt("same_type_neighbors", 0)
    agent.newVariableUInt("total_neighbors_count", 0)
    agent.newVariableUInt("is_boundary_agent", 0)
    agent.newVariableUInt("is_boundary_cooperator", 0)
    agent.newVariableUInt("is_bulk_cooperator", 0)
    agent.newVariableUInt("agent_type", 0)

    if group_mode == "2group":
        for suffix in ("A", "B"):
            agent.newVariableUInt(f"cooperator_{suffix}", 0)
            agent.newVariableUInt(f"count_type_{suffix}", 0)
            agent.newVariableUInt(f"same_type_neighbors_{suffix}", 0)
            agent.newVariableUInt(f"total_neighbors_count_{suffix}", 0)
        metrics_kernel = CALCULATE_LOCAL_METRICS_2GROUP_FUNC
    else:
        for idx in (1, 2, 3, 4):
            agent.newVariableUInt(f"cooperator_type_{idx}", 0)
            agent.newVariableUInt(f"count_type_{idx}", 0)
            agent.newVariableUInt(f"same_type_neighbors_type_{idx}", 0)
            agent.newVariableUInt(f"total_neighbors_count_type_{idx}", 0)
        metrics_kernel = CALCULATE_LOCAL_METRICS_4GROUP_FUNC

    fn_output = agent.newRTCFunction("output_state_func", OUTPUT_STATE_FUNC)
    fn_output.setMessageOutput("agent_state_message")

    fn_util = agent.newRTCFunction("calculate_utility_func", CALCULATE_UTILITY_FUNC)
    fn_util.setMessageInput("agent_state_message")
    fn_util.setMessageOutput("utility_message")

    fn_metrics = agent.newRTCFunction("calculate_local_metrics_func", metrics_kernel)
    fn_metrics.setMessageInput("agent_state_message")

    fn_decide = agent.newRTCFunction("decide_updates_func", DECIDE_UPDATES_FUNC)
    fn_decide.setMessageInput("utility_message")

    agent.newRTCFunction("mutate_func", MUTATE_FUNC)
    agent.newRTCFunction("advance_func", ADVANCE_FUNC)

    # --- Execution Layers ---
    model.newLayer("Output State").addAgentFunction("CulturalAgent", "output_state_func")
    model.newLayer("Calculate Utility").addAgentFunction("CulturalAgent", "calculate_utility_func")
    model.newLayer("Calculate Local Metrics").addAgentFunction("CulturalAgent", "calculate_local_metrics_func")
    model.newLayer("Decide Updates").addAgentFunction("CulturalAgent", "decide_updates_func")
    model.newLayer("Mutate").addAgentFunction("CulturalAgent", "mutate_func")
    model.newLayer("Advance State").addAgentFunction("CulturalAgent", "advance_func")

    init_fn = InitFunction(params, history=history)
    step_fn = StepFunction(group_mode=group_mode, history=history)
    model.addInitFunction(init_fn)
    model.addStepFunction(step_fn)

    return model, init_fn, step_fn


def run_single_snapshot(params, num_steps, group_mode="2group"):
    """
    Runs a single FLAME GPU 2 simulation and returns:
      - grid_states: (L, L) int numpy array (0..3 for '2group', 0..7 for '4group')
      - model_df: pandas DataFrame of per-step model metrics (Step 0..num_steps)
    """
    L = int(params["L"])
    history = []
    model, _init_fn, _step_fn = build_model(
        params,
        group_mode=group_mode,
        history=history,
        model_name=f"CulturalGameSnapshot_{group_mode}",
    )

    sim = pyflamegpu.CUDASimulation(model)
    sim.SimulationConfig().steps = int(num_steps)
    if params.get("seed") is not None:
        sim.SimulationConfig().random_seed = int(params["seed"])
    sim.simulate()

    agent_pop = pyflamegpu.AgentVector(model.Agent("CulturalAgent"))
    sim.getPopulationData(agent_pop)

    grid_states = np.full((L, L), -1, dtype=int)
    for agent in agent_pop:
        ix = agent.getVariableInt("ix")
        iy = agent.getVariableInt("iy")
        strategy = agent.getVariableUInt("strategy")
        c_val = agent.getVariableFloat("C")

        if group_mode == "2group":
            state = (0 if strategy == 0 else 1) if c_val < 0.5 else (2 if strategy == 0 else 3)
        else:
            if c_val < 0.25:
                state = 0 if strategy == 0 else 1
            elif c_val < 0.50:
                state = 2 if strategy == 0 else 3
            elif c_val < 0.75:
                state = 4 if strategy == 0 else 5
            else:
                state = 6 if strategy == 0 else 7

        grid_states[iy, ix] = state

    return grid_states, pd.DataFrame(history)
