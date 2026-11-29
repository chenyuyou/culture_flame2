"""
FLAME GPU 2 host functions (InitFunction & StepFunction) shared by all experiments.
Supports both ensemble parameter sweeps (via Environment properties & JSON logs)
and single-run snapshot simulations (via optional in-memory history list).
"""

import random
import numpy as np
import pyflamegpu


class InitFunction(pyflamegpu.HostFunction):
    """Initializes the Prisoner's Dilemma payoff matrix and L x L agent lattice."""

    def __init__(self, params, history=None):
        super().__init__()
        self.params = params
        self.history = history

    def run(self, FLAMEGPU):
        L = int(self.params["L"])
        b = float(self.params["b"])
        initial_coop_ratio = float(self.params["initial_coop_ratio"])
        C_dist = self.params["C_dist"]
        mu = float(self.params["mu"])
        sigma = float(self.params["sigma"])

        FLAMEGPU.environment.setPropertyUInt("agent_count", L * L)
        FLAMEGPU.environment.setPropertyUInt("GRID_DIM_L", L)

        # Payoff matrix: payoff[my_strategy][neighbor_strategy]
        # 0 = Defect (D), 1 = Cooperate (C)
        payoff = FLAMEGPU.environment.getMacroPropertyFloat("payoff")
        payoff[0][0] = 0.0  # (D, D): P = 0
        payoff[0][1] = b    # (D, C): T = b
        payoff[1][0] = 0.0  # (C, D): S = 0
        payoff[1][1] = 1.0  # (C, C): R = 1

        # Seed: prefer RunPlanVector's random_seed env property if non-zero, else params['seed']
        env_seed = FLAMEGPU.environment.getPropertyUInt("random_seed")
        sim_seed = int(env_seed) if env_seed != 0 else self.params.get("seed", None)
        rng = random.Random(sim_seed)
        np_rng = np.random.default_rng(sim_seed)

        agents = FLAMEGPU.agent("CulturalAgent")
        strategies = []
        c_values = []

        for iy in range(L):
            for ix in range(L):
                agent = agents.newAgent()
                agent.setVariableInt("ix", ix)
                agent.setVariableInt("iy", iy)

                strategy = 1 if rng.random() < initial_coop_ratio else 0
                agent.setVariableUInt("strategy", strategy)
                agent.setVariableUInt("next_strategy", strategy)

                if C_dist == "uniform":
                    c_val = rng.random()
                elif C_dist == "bimodal":
                    c_val = 0.0 if rng.random() < (1.0 - mu) else 1.0
                elif C_dist == "normal":
                    c_val = float(np.clip(np_rng.normal(mu, sigma), 0.0, 1.0))
                elif C_dist == "fixed":
                    c_val = float(np.clip(mu, 0.0, 1.0))
                else:
                    c_val = rng.random()

                agent.setVariableFloat("C", c_val)
                agent.setVariableFloat("next_C", c_val)
                agent.setVariableFloat("current_utility", 0.0)

                if self.history is not None:
                    strategies.append(strategy)
                    c_values.append(c_val)

        if self.history is not None:
            self.history.append({
                "CooperationRate": float(np.mean(strategies)),
                "AvgC": float(np.mean(c_values)),
                "StdC": float(np.std(c_values)),
                "SegregationIndexStrategy": 0.0,
                "SegregationIndexType": 0.0,
                "BoundaryFraction": 0.0,
                "BoundaryCoopRate": 0.0,
                "BulkCoopRate": 0.0,
            })


class StepFunction(pyflamegpu.HostFunction):
    """Reduces per-agent observables into model-level metrics after each step."""

    def __init__(self, group_mode="2group", history=None):
        super().__init__()
        self.group_mode = group_mode
        self.history = history

    def run(self, FLAMEGPU):
        agents = FLAMEGPU.agent("CulturalAgent")
        agent_count = agents.count()

        avg_coop_rate, std_coop_rate = agents.meanStandardDeviationUInt("strategy")
        FLAMEGPU.environment.setPropertyFloat("coop_rate", avg_coop_rate)
        FLAMEGPU.environment.setPropertyFloat("std_coop_rate", std_coop_rate)
        FLAMEGPU.environment.setPropertyFloat("defection_rate", 1.0 - avg_coop_rate)
        FLAMEGPU.environment.setPropertyFloat("std_defection_rate", std_coop_rate)

        avg_C, std_C = agents.meanStandardDeviationFloat("C")
        FLAMEGPU.environment.setPropertyFloat("avg_C", avg_C)
        FLAMEGPU.environment.setPropertyFloat("std_C", std_C)

        total_same_strategy = agents.sumUInt("same_strategy_neighbors")
        total_same_type = agents.sumUInt("same_type_neighbors")
        total_neighbors = agents.sumUInt("total_neighbors_count")

        if total_neighbors > 0:
            seg_strategy = (2.0 * total_same_strategy - total_neighbors) / total_neighbors
            seg_type = float(total_same_type) / total_neighbors
        else:
            seg_strategy = 0.0
            seg_type = 0.0

        FLAMEGPU.environment.setPropertyFloat("segregation_index_strategy", seg_strategy)
        FLAMEGPU.environment.setPropertyFloat("segregation_index_type", seg_type)

        total_boundary = agents.sumUInt("is_boundary_agent")
        total_boundary_coop = agents.sumUInt("is_boundary_cooperator")
        total_bulk_coop = agents.sumUInt("is_bulk_cooperator")
        total_bulk = agent_count - total_boundary

        boundary_frac = float(total_boundary) / agent_count if agent_count > 0 else 0.0
        boundary_coop_rate = float(total_boundary_coop) / total_boundary if total_boundary > 0 else 0.0
        bulk_coop_rate = float(total_bulk_coop) / total_bulk if total_bulk > 0 else 0.0

        FLAMEGPU.environment.setPropertyFloat("boundary_fraction", boundary_frac)
        FLAMEGPU.environment.setPropertyFloat("boundary_coop_rate", boundary_coop_rate)
        FLAMEGPU.environment.setPropertyFloat("bulk_coop_rate", bulk_coop_rate)

        if self.group_mode == "2group":
            for suffix in ("A", "B"):
                cnt = agents.sumUInt(f"count_type_{suffix}")
                coops = agents.sumUInt(f"cooperator_{suffix}")
                same_nb = agents.sumUInt(f"same_type_neighbors_{suffix}")
                tot_nb = agents.sumUInt(f"total_neighbors_count_{suffix}")
                FLAMEGPU.environment.setPropertyFloat(
                    f"coop_rate_{suffix}", float(coops) / cnt if cnt > 0 else 0.0
                )
                FLAMEGPU.environment.setPropertyFloat(
                    f"segregation_index_type_{suffix}", float(same_nb) / tot_nb if tot_nb > 0 else 0.0
                )
        elif self.group_mode == "4group":
            for idx in (1, 2, 3, 4):
                cnt = agents.sumUInt(f"count_type_{idx}")
                coops = agents.sumUInt(f"cooperator_type_{idx}")
                same_nb = agents.sumUInt(f"same_type_neighbors_type_{idx}")
                tot_nb = agents.sumUInt(f"total_neighbors_count_type_{idx}")
                FLAMEGPU.environment.setPropertyFloat(
                    f"coop_rate_type_{idx}", float(coops) / cnt if cnt > 0 else 0.0
                )
                FLAMEGPU.environment.setPropertyFloat(
                    f"segregation_index_type_{idx}", float(same_nb) / tot_nb if tot_nb > 0 else 0.0
                )

        if self.history is not None:
            self.history.append({
                "CooperationRate": float(avg_coop_rate),
                "AvgC": float(avg_C),
                "StdC": float(std_C),
                "SegregationIndexStrategy": float(seg_strategy),
                "SegregationIndexType": float(seg_type),
                "BoundaryFraction": float(boundary_frac),
                "BoundaryCoopRate": float(boundary_coop_rate),
                "BulkCoopRate": float(bulk_coop_rate),
            })
