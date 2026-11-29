"""
Unified CUDA RTC agent functions for the Cultural Weight-Dependent Spatial Prisoner's Dilemma model.

Reference:
  Wang, J., Sun, J., & Chen, Y. (2025). Effective utility-driven spatial segregation and its
  impact on cooperation evolution: A cultural weight-dependent perspective.
  Chaos, Solitons and Fractals, 199, 116796.
"""

OUTPUT_STATE_FUNC = r"""
FLAMEGPU_AGENT_FUNCTION(output_state_func, flamegpu::MessageNone, flamegpu::MessageArray2D) {
    const int ix = FLAMEGPU->getVariable<int>("ix");
    const int iy = FLAMEGPU->getVariable<int>("iy");
    FLAMEGPU->message_out.setIndex(ix, iy);
    FLAMEGPU->message_out.setVariable<flamegpu::id_t>("id", FLAMEGPU->getID());
    FLAMEGPU->message_out.setVariable<unsigned int>("strategy", FLAMEGPU->getVariable<unsigned int>("strategy"));
    FLAMEGPU->message_out.setVariable<float>("C", FLAMEGPU->getVariable<float>("C"));
    return flamegpu::ALIVE;
}
"""

# Phase 1: Calculate accumulated culturally-weighted utility (Eqs. 1-2)
CALCULATE_UTILITY_FUNC = r"""
FLAMEGPU_AGENT_FUNCTION(calculate_utility_func, flamegpu::MessageArray2D, flamegpu::MessageArray2D) {
    const int self_ix = FLAMEGPU->getVariable<int>("ix");
    const int self_iy = FLAMEGPU->getVariable<int>("iy");
    const unsigned int self_strategy = FLAMEGPU->getVariable<unsigned int>("strategy");
    const float self_C = FLAMEGPU->getVariable<float>("C");
    auto payoff = FLAMEGPU->environment.getMacroProperty<float, 2, 2>("payoff");

    float total_utility = 0.0f;

    // Moore neighborhood (8 neighbors) with periodic boundary conditions
    for (const auto& neighbor_msg : FLAMEGPU->message_in.wrap(self_ix, self_iy, 1)) {
        const unsigned int neighbor_strategy = neighbor_msg.getVariable<unsigned int>("strategy");
        const float my_payoff = payoff[self_strategy][neighbor_strategy];
        const float neighbor_payoff = payoff[neighbor_strategy][self_strategy];
        total_utility += (1.0f - self_C) * my_payoff + self_C * neighbor_payoff;
    }

    FLAMEGPU->setVariable<float>("current_utility", total_utility);

    FLAMEGPU->message_out.setIndex(self_ix, self_iy);
    FLAMEGPU->message_out.setVariable<flamegpu::id_t>("id", FLAMEGPU->getID());
    FLAMEGPU->message_out.setVariable<float>("utility", total_utility);
    FLAMEGPU->message_out.setVariable<unsigned int>("strategy", self_strategy);
    FLAMEGPU->message_out.setVariable<float>("C", self_C);
    return flamegpu::ALIVE;
}
"""

# Local metrics for 2 cultural groups (Main text: Self-Interested C < 0.5, Other-Regarding C >= 0.5)
CALCULATE_LOCAL_METRICS_2GROUP_FUNC = r"""
FLAMEGPU_AGENT_FUNCTION(calculate_local_metrics_func, flamegpu::MessageArray2D, flamegpu::MessageNone) {
    const int self_ix = FLAMEGPU->getVariable<int>("ix");
    const int self_iy = FLAMEGPU->getVariable<int>("iy");
    const unsigned int self_strategy = FLAMEGPU->getVariable<unsigned int>("strategy");
    const float self_C = FLAMEGPU->getVariable<float>("C");
    const float C_threshold = 0.5f;

    const unsigned int self_type = (self_C < C_threshold) ? 1u : 2u;  // 1: Self-Interested (A), 2: Other-Regarding (B)
    FLAMEGPU->setVariable<unsigned int>("agent_type", self_type);

    unsigned int same_strategy_count = 0;
    unsigned int same_type_count = 0;
    unsigned int total_neighbors = 0;
    bool has_different_neighbor = false;

    const unsigned int is_type_A = (self_type == 1u) ? 1u : 0u;
    const unsigned int is_type_B = (self_type == 2u) ? 1u : 0u;
    const unsigned int is_cooperator = (self_strategy == 1u) ? 1u : 0u;

    for (const auto& neighbor_msg : FLAMEGPU->message_in.wrap(self_ix, self_iy, 1)) {
        total_neighbors++;
        const unsigned int neighbor_strategy = neighbor_msg.getVariable<unsigned int>("strategy");
        const float neighbor_C = neighbor_msg.getVariable<float>("C");

        if (neighbor_strategy == self_strategy) {
            same_strategy_count++;
        }

        const unsigned int neighbor_type = (neighbor_C < C_threshold) ? 1u : 2u;
        if (neighbor_type == self_type) {
            same_type_count++;
        } else {
            has_different_neighbor = true;
        }
    }

    FLAMEGPU->setVariable<unsigned int>("same_strategy_neighbors", same_strategy_count);
    FLAMEGPU->setVariable<unsigned int>("same_type_neighbors", same_type_count);
    FLAMEGPU->setVariable<unsigned int>("total_neighbors_count", total_neighbors);
    FLAMEGPU->setVariable<unsigned int>("is_boundary_agent", has_different_neighbor ? 1u : 0u);

    if (is_cooperator) {
        FLAMEGPU->setVariable<unsigned int>("is_boundary_cooperator", has_different_neighbor ? 1u : 0u);
        FLAMEGPU->setVariable<unsigned int>("is_bulk_cooperator", has_different_neighbor ? 0u : 1u);
    } else {
        FLAMEGPU->setVariable<unsigned int>("is_boundary_cooperator", 0u);
        FLAMEGPU->setVariable<unsigned int>("is_bulk_cooperator", 0u);
    }

    // Group-specific accumulators for reduction in StepFunction
    FLAMEGPU->setVariable<unsigned int>("cooperator_A", is_type_A * is_cooperator);
    FLAMEGPU->setVariable<unsigned int>("cooperator_B", is_type_B * is_cooperator);
    FLAMEGPU->setVariable<unsigned int>("count_type_A", is_type_A);
    FLAMEGPU->setVariable<unsigned int>("count_type_B", is_type_B);
    FLAMEGPU->setVariable<unsigned int>("same_type_neighbors_A", is_type_A * same_type_count);
    FLAMEGPU->setVariable<unsigned int>("same_type_neighbors_B", is_type_B * same_type_count);
    FLAMEGPU->setVariable<unsigned int>("total_neighbors_count_A", is_type_A * total_neighbors);
    FLAMEGPU->setVariable<unsigned int>("total_neighbors_count_B", is_type_B * total_neighbors);

    return flamegpu::ALIVE;
}
"""

# Local metrics for 4 cultural groups (Appendix A.1: SSI, WSI, WOR, SOR)
CALCULATE_LOCAL_METRICS_4GROUP_FUNC = r"""
FLAMEGPU_AGENT_FUNCTION(calculate_local_metrics_func, flamegpu::MessageArray2D, flamegpu::MessageNone) {
    const int self_ix = FLAMEGPU->getVariable<int>("ix");
    const int self_iy = FLAMEGPU->getVariable<int>("iy");
    const unsigned int self_strategy = FLAMEGPU->getVariable<unsigned int>("strategy");
    const float self_C = FLAMEGPU->getVariable<float>("C");

    unsigned int self_type;
    if (self_C < 0.25f) self_type = 1u;       // SSI: [0.00, 0.25)
    else if (self_C < 0.50f) self_type = 2u;  // WSI: [0.25, 0.50)
    else if (self_C < 0.75f) self_type = 3u;  // WOR: [0.50, 0.75)
    else self_type = 4u;                      // SOR: [0.75, 1.00]

    FLAMEGPU->setVariable<unsigned int>("agent_type", self_type);

    unsigned int same_strategy_count = 0;
    unsigned int same_type_count = 0;
    unsigned int total_neighbors = 0;
    bool has_different_neighbor = false;

    const unsigned int is_t1 = (self_type == 1u) ? 1u : 0u;
    const unsigned int is_t2 = (self_type == 2u) ? 1u : 0u;
    const unsigned int is_t3 = (self_type == 3u) ? 1u : 0u;
    const unsigned int is_t4 = (self_type == 4u) ? 1u : 0u;
    const unsigned int is_cooperator = (self_strategy == 1u) ? 1u : 0u;

    for (const auto& neighbor_msg : FLAMEGPU->message_in.wrap(self_ix, self_iy, 1)) {
        total_neighbors++;
        const unsigned int neighbor_strategy = neighbor_msg.getVariable<unsigned int>("strategy");
        const float neighbor_C = neighbor_msg.getVariable<float>("C");

        if (neighbor_strategy == self_strategy) {
            same_strategy_count++;
        }

        unsigned int neighbor_type;
        if (neighbor_C < 0.25f) neighbor_type = 1u;
        else if (neighbor_C < 0.50f) neighbor_type = 2u;
        else if (neighbor_C < 0.75f) neighbor_type = 3u;
        else neighbor_type = 4u;

        if (neighbor_type == self_type) {
            same_type_count++;
        } else {
            has_different_neighbor = true;
        }
    }

    FLAMEGPU->setVariable<unsigned int>("same_strategy_neighbors", same_strategy_count);
    FLAMEGPU->setVariable<unsigned int>("same_type_neighbors", same_type_count);
    FLAMEGPU->setVariable<unsigned int>("total_neighbors_count", total_neighbors);
    FLAMEGPU->setVariable<unsigned int>("is_boundary_agent", has_different_neighbor ? 1u : 0u);

    if (is_cooperator) {
        FLAMEGPU->setVariable<unsigned int>("is_boundary_cooperator", has_different_neighbor ? 1u : 0u);
        FLAMEGPU->setVariable<unsigned int>("is_bulk_cooperator", has_different_neighbor ? 0u : 1u);
    } else {
        FLAMEGPU->setVariable<unsigned int>("is_boundary_cooperator", 0u);
        FLAMEGPU->setVariable<unsigned int>("is_bulk_cooperator", 0u);
    }

    // 4-group accumulators for reduction in StepFunction
    FLAMEGPU->setVariable<unsigned int>("cooperator_type_1", is_t1 * is_cooperator);
    FLAMEGPU->setVariable<unsigned int>("cooperator_type_2", is_t2 * is_cooperator);
    FLAMEGPU->setVariable<unsigned int>("cooperator_type_3", is_t3 * is_cooperator);
    FLAMEGPU->setVariable<unsigned int>("cooperator_type_4", is_t4 * is_cooperator);

    FLAMEGPU->setVariable<unsigned int>("count_type_1", is_t1);
    FLAMEGPU->setVariable<unsigned int>("count_type_2", is_t2);
    FLAMEGPU->setVariable<unsigned int>("count_type_3", is_t3);
    FLAMEGPU->setVariable<unsigned int>("count_type_4", is_t4);

    FLAMEGPU->setVariable<unsigned int>("same_type_neighbors_type_1", is_t1 * same_type_count);
    FLAMEGPU->setVariable<unsigned int>("same_type_neighbors_type_2", is_t2 * same_type_count);
    FLAMEGPU->setVariable<unsigned int>("same_type_neighbors_type_3", is_t3 * same_type_count);
    FLAMEGPU->setVariable<unsigned int>("same_type_neighbors_type_4", is_t4 * same_type_count);

    FLAMEGPU->setVariable<unsigned int>("total_neighbors_count_type_1", is_t1 * total_neighbors);
    FLAMEGPU->setVariable<unsigned int>("total_neighbors_count_type_2", is_t2 * total_neighbors);
    FLAMEGPU->setVariable<unsigned int>("total_neighbors_count_type_3", is_t3 * total_neighbors);
    FLAMEGPU->setVariable<unsigned int>("total_neighbors_count_type_4", is_t4 * total_neighbors);

    return flamegpu::ALIVE;
}
"""

# Phases 2 & 3: Decide Strategy Update (Eq. 3) and Decide Culture Update (Eq. 4)
DECIDE_UPDATES_FUNC = r"""
#include <cmath>

struct NeighborUtilityInfo {
    float utility;
    unsigned int strategy;
    float C;
};

FLAMEGPU_AGENT_FUNCTION(decide_updates_func, flamegpu::MessageArray2D, flamegpu::MessageNone) {
    const int self_ix = FLAMEGPU->getVariable<int>("ix");
    const int self_iy = FLAMEGPU->getVariable<int>("iy");
    const float self_utility = FLAMEGPU->getVariable<float>("current_utility");
    const unsigned int current_strategy = FLAMEGPU->getVariable<unsigned int>("strategy");
    const float current_C = FLAMEGPU->getVariable<float>("C");

    unsigned int next_strategy = current_strategy;
    float next_C = current_C;

    const float K = FLAMEGPU->environment.getProperty<float>("K");
    const float K_C = FLAMEGPU->environment.getProperty<float>("K_C");
    const float p_update_C = FLAMEGPU->environment.getProperty<float>("p_update_C");

    const unsigned int MAX_NEIGHBORS = 8;
    NeighborUtilityInfo neighbors_utility_info[MAX_NEIGHBORS];
    unsigned int neighbor_count = 0;

    for (const auto& neighbor_msg : FLAMEGPU->message_in.wrap(self_ix, self_iy, 1)) {
        if (neighbor_count < MAX_NEIGHBORS) {
            neighbors_utility_info[neighbor_count].utility = neighbor_msg.getVariable<float>("utility");
            neighbors_utility_info[neighbor_count].strategy = neighbor_msg.getVariable<unsigned int>("strategy");
            neighbors_utility_info[neighbor_count].C = neighbor_msg.getVariable<float>("C");
            neighbor_count++;
        }
    }

    if (neighbor_count > 0) {
        // Phase 2: Randomly select neighbor l for strategy comparison
        const unsigned int idx_s = FLAMEGPU->random.uniform<unsigned int>(0u, neighbor_count - 1);
        const NeighborUtilityInfo& nb_s = neighbors_utility_info[idx_s];
        const float delta_u_s = nb_s.utility - self_utility;

        float prob_adopt_strategy = 0.0f;
        if (K > 1e-9f) {
            const float arg_s = fmaxf(-70.0f, fminf(70.0f, -delta_u_s / K));
            prob_adopt_strategy = 1.0f / (1.0f + expf(arg_s));
        } else {
            prob_adopt_strategy = (delta_u_s > 0.0f) ? 1.0f : 0.0f;
        }
        if (FLAMEGPU->random.uniform<float>() < prob_adopt_strategy) {
            next_strategy = nb_s.strategy;
        }

        // Phase 3: Conditional culture update with independent random neighbor m
        if (FLAMEGPU->random.uniform<float>() < p_update_C) {
            const unsigned int idx_c = FLAMEGPU->random.uniform<unsigned int>(0u, neighbor_count - 1);
            const NeighborUtilityInfo& nb_c = neighbors_utility_info[idx_c];
            const float delta_u_c = nb_c.utility - self_utility;

            float prob_adopt_culture = 0.0f;
            if (K_C > 1e-9f) {
                const float arg_c = fmaxf(-70.0f, fminf(70.0f, -delta_u_c / K_C));
                prob_adopt_culture = 1.0f / (1.0f + expf(arg_c));
            } else {
                prob_adopt_culture = (delta_u_c > 0.0f) ? 1.0f : 0.0f;
            }
            if (FLAMEGPU->random.uniform<float>() < prob_adopt_culture) {
                next_C = fmaxf(0.0f, fminf(1.0f, nb_c.C));
            }
        }
    }

    FLAMEGPU->setVariable<unsigned int>("next_strategy", next_strategy);
    FLAMEGPU->setVariable<float>("next_C", next_C);
    return flamegpu::ALIVE;
}
"""

# Phase 4: Strategy and Cultural Weight Mutation
MUTATE_FUNC = r"""
FLAMEGPU_AGENT_FUNCTION(mutate_func, flamegpu::MessageNone, flamegpu::MessageNone) {
    const float p_mut_strategy = FLAMEGPU->environment.getProperty<float>("p_mut_strategy");
    const float p_mut_culture = FLAMEGPU->environment.getProperty<float>("p_mut_culture");
    unsigned int current_next_strategy = FLAMEGPU->getVariable<unsigned int>("next_strategy");
    float current_next_C = FLAMEGPU->getVariable<float>("next_C");

    if (FLAMEGPU->random.uniform<float>() < p_mut_strategy) {
        current_next_strategy = FLAMEGPU->random.uniform<unsigned int>(0u, 1u);
    }
    if (FLAMEGPU->random.uniform<float>() < p_mut_culture) {
        current_next_C = FLAMEGPU->random.uniform<float>(0.0f, 1.0f);
    }

    FLAMEGPU->setVariable<unsigned int>("next_strategy", current_next_strategy);
    FLAMEGPU->setVariable<float>("next_C", current_next_C);
    return flamegpu::ALIVE;
}
"""

ADVANCE_FUNC = r"""
FLAMEGPU_AGENT_FUNCTION(advance_func, flamegpu::MessageNone, flamegpu::MessageNone) {
    FLAMEGPU->setVariable<unsigned int>("strategy", FLAMEGPU->getVariable<unsigned int>("next_strategy"));
    FLAMEGPU->setVariable<float>("C", FLAMEGPU->getVariable<float>("next_C"));
    return flamegpu::ALIVE;
}
"""
