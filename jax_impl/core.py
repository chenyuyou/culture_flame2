"""
Unified JAX implementation (jit + vmap + fori_loop) for:
  Wang, J., Sun, J., & Chen, Y. (2025). Effective utility-driven spatial segregation and its
  impact on cooperation evolution: A cultural weight-dependent perspective.
  Chaos, Solitons and Fractals, 199, 116796.

Key advantages over FLAME GPU 2 for L x L lattice games:
  - Runs hundreds of independent ensemble trajectories simultaneously via `jax.vmap`
  - Zero per-step Python callbacks or JSON disk I/O (compiled end-to-end via XLA)
  - Burn-in steps skip metric computation; steady-state window accumulates directly on GPU
  - Outputs the exact same DataFrame / .pkl / .npy schemas expected by `plotting/*.py`
"""

from functools import partial
import os
import pickle
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp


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
    "steps": 10000,
    "num_runs": 1000,
    "steady_state_window": 1000,
    "seed": 42,
}

# 8 Moore neighborhood shifts (dy, dx)
_MOORE_SHIFTS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)

METRICS_2GROUP_NAMES = (
    "CooperationRate",
    "AverageCulture",
    "SegregationIndexType",
    "BoundaryFraction",
    "BoundaryCoopRate",
    "BulkCoopRate",
    "CooperationRate_A",
    "CooperationRate_B",
    "SegregationIndex_A",
    "SegregationIndex_B",
)

METRICS_4GROUP_NAMES = (
    "CooperationRate",
    "AverageCulture",
    "SegregationIndexType",
    "BoundaryFraction",
    "BoundaryCoopRate",
    "BulkCoopRate",
    "CooperationRate_type_1",
    "CooperationRate_type_2",
    "CooperationRate_type_3",
    "CooperationRate_type_4",
    "SegregationIndex_type_1",
    "SegregationIndex_type_2",
    "SegregationIndex_type_3",
    "SegregationIndex_type_4",
)


def _moore_neighbors(arr):
    """Returns stacked 8 Moore neighbors of shape (8, L, L) with periodic wrap."""
    return jnp.stack(
        [jnp.roll(arr, shift=(dy, dx), axis=(0, 1)) for dy, dx in _MOORE_SHIFTS],
        axis=0,
    )


def _init_state(key, L, initial_coop_ratio):
    k1, k2 = jax.random.split(key)
    strategy = (jax.random.uniform(k1, (L, L)) < initial_coop_ratio).astype(jnp.int32)
    C = jax.random.uniform(k2, (L, L), dtype=jnp.float32)
    return strategy, C


def _game_step(strategy, C, key, b, K, K_C, p_update_C, p_mut_strategy, p_mut_culture):
    """Executes one synchronous 4-phase step (Paper Section 2, Eqs. 1-4)."""
    L = strategy.shape[0]
    keys = jax.random.split(key, 9)

    nb_s = _moore_neighbors(strategy)  # (8, L, L)
    nb_c = _moore_neighbors(C)         # (8, L, L)

    # Phase 1: Culturally-weighted accumulated utility (Eqs. 1-2)
    # Payoff: (C,C)=1, (C,D)=0, (D,C)=b, (D,D)=0
    nb_s_f = nb_s.astype(jnp.float32)
    s_f = strategy.astype(jnp.float32)
    my_payoff = jnp.where(strategy[None, :, :] == 1, nb_s_f, b * nb_s_f)
    nb_payoff = jnp.where(nb_s == 1, s_f[None, :, :], b * s_f[None, :, :])
    utility = jnp.sum((1.0 - C[None, :, :]) * my_payoff + C[None, :, :] * nb_payoff, axis=0)

    nb_u = _moore_neighbors(utility)   # (8, L, L)

    # Phase 2: Strategy update (Fermi rule, Eq. 3)
    idx_s = jax.random.randint(keys[0], (L, L), 0, 8)
    u_l = jnp.take_along_axis(nb_u, idx_s[None, :, :], axis=0)[0]
    s_l = jnp.take_along_axis(nb_s, idx_s[None, :, :], axis=0)[0]
    delta_s = u_l - utility
    prob_s = jnp.where(
        K > 1e-9,
        jax.nn.sigmoid(jnp.clip(delta_s / jnp.maximum(K, 1e-9), -70.0, 70.0)),
        (delta_s > 0.0).astype(jnp.float32),
    )
    next_s = jnp.where(jax.random.uniform(keys[1], (L, L)) < prob_s, s_l, strategy)

    # Phase 3: Cultural weight update (Fermi rule, Eq. 4, independent neighbor m)
    idx_c = jax.random.randint(keys[2], (L, L), 0, 8)
    u_m = jnp.take_along_axis(nb_u, idx_c[None, :, :], axis=0)[0]
    c_m = jnp.take_along_axis(nb_c, idx_c[None, :, :], axis=0)[0]
    delta_c = u_m - utility
    prob_c = jnp.where(
        K_C > 1e-9,
        jax.nn.sigmoid(jnp.clip(delta_c / jnp.maximum(K_C, 1e-9), -70.0, 70.0)),
        (delta_c > 0.0).astype(jnp.float32),
    )
    adopt_c = (jax.random.uniform(keys[3], (L, L)) < p_update_C) & (
        jax.random.uniform(keys[4], (L, L)) < prob_c
    )
    next_c = jnp.where(adopt_c, c_m, C)

    # Phase 4: Strategy and cultural mutation
    mut_s = jax.random.uniform(keys[5], (L, L)) < p_mut_strategy
    next_s = jnp.where(mut_s, jax.random.randint(keys[6], (L, L), 0, 2), next_s)
    mut_c = jax.random.uniform(keys[7], (L, L)) < p_mut_culture
    next_c = jnp.where(mut_c, jax.random.uniform(keys[8], (L, L), dtype=jnp.float32), next_c)

    return next_s, next_c


def _compute_metrics_2group(strategy, C):
    """Computes the 10 scalar observables for the 2-group classification (C < 0.5 vs C >= 0.5)."""
    s_f = strategy.astype(jnp.float32)
    g2 = C >= 0.5
    nb_g2 = _moore_neighbors(g2)
    same_cnt = jnp.sum(nb_g2 == g2[None, :, :], axis=0).astype(jnp.float32)
    is_bnd = (same_cnt < 8.0).astype(jnp.float32)
    is_blk = 1.0 - is_bnd

    coop_rate = jnp.mean(s_f)
    avg_c = jnp.mean(C)
    seg_type = jnp.mean(same_cnt) / 8.0
    bnd_frac = jnp.mean(is_bnd)
    bnd_coop = jnp.sum(is_bnd * s_f) / jnp.maximum(jnp.sum(is_bnd), 1.0)
    blk_coop = jnp.sum(is_blk * s_f) / jnp.maximum(jnp.sum(is_blk), 1.0)

    is_A = (~g2).astype(jnp.float32)
    is_B = g2.astype(jnp.float32)
    coop_A = jnp.sum(is_A * s_f) / jnp.maximum(jnp.sum(is_A), 1.0)
    coop_B = jnp.sum(is_B * s_f) / jnp.maximum(jnp.sum(is_B), 1.0)
    seg_A = jnp.sum(is_A * same_cnt) / jnp.maximum(8.0 * jnp.sum(is_A), 1.0)
    seg_B = jnp.sum(is_B * same_cnt) / jnp.maximum(8.0 * jnp.sum(is_B), 1.0)

    return jnp.array([
        coop_rate, avg_c, seg_type, bnd_frac, bnd_coop, blk_coop,
        coop_A, coop_B, seg_A, seg_B,
    ], dtype=jnp.float32)


def _compute_metrics_4group(strategy, C):
    """Computes the 14 scalar observables for the 4-group classification (Appendix A.1)."""
    s_f = strategy.astype(jnp.float32)
    g4 = jnp.clip(jnp.floor(C * 4.0).astype(jnp.int32), 0, 3)
    nb_g4 = _moore_neighbors(g4)
    same_cnt = jnp.sum(nb_g4 == g4[None, :, :], axis=0).astype(jnp.float32)
    is_bnd = (same_cnt < 8.0).astype(jnp.float32)
    is_blk = 1.0 - is_bnd

    coop_rate = jnp.mean(s_f)
    avg_c = jnp.mean(C)
    seg_type = jnp.mean(same_cnt) / 8.0
    bnd_frac = jnp.mean(is_bnd)
    bnd_coop = jnp.sum(is_bnd * s_f) / jnp.maximum(jnp.sum(is_bnd), 1.0)
    blk_coop = jnp.sum(is_blk * s_f) / jnp.maximum(jnp.sum(is_blk), 1.0)

    group_coops = []
    group_segs = []
    for t in range(4):
        mask = (g4 == t).astype(jnp.float32)
        cnt = jnp.maximum(jnp.sum(mask), 1.0)
        group_coops.append(jnp.sum(mask * s_f) / cnt)
        group_segs.append(jnp.sum(mask * same_cnt) / (8.0 * cnt))

    return jnp.array([
        coop_rate, avg_c, seg_type, bnd_frac, bnd_coop, blk_coop,
        *group_coops, *group_segs,
    ], dtype=jnp.float32)


@partial(jax.jit, static_argnames=("L", "steps", "steady_state_window", "group_mode"))
def _run_batch_steady_state(
    keys, L, steps, steady_state_window, group_mode,
    initial_coop_ratio, b, K, K_C, p_update_C, p_mut_strategy, p_mut_culture
):
    """Runs a batch of independent simulations in parallel on GPU and returns per-run steady-state means."""
    metric_fn = _compute_metrics_2group if group_mode == "2group" else _compute_metrics_4group
    n_metrics = len(METRICS_2GROUP_NAMES) if group_mode == "2group" else len(METRICS_4GROUP_NAMES)
    burn_in = max(0, steps - steady_state_window)
    window = max(1, min(steps, steady_state_window))

    def single_run(run_key):
        init_key, loop_key = jax.random.split(run_key)
        s0, c0 = _init_state(init_key, L, initial_coop_ratio)

        def burn_body(i, carry):
            s, c, k = carry
            k, step_k = jax.random.split(k)
            s, c = _game_step(s, c, step_k, b, K, K_C, p_update_C, p_mut_strategy, p_mut_culture)
            return s, c, k

        s, c, k = jax.lax.fori_loop(0, burn_in, burn_body, (s0, c0, loop_key))

        def measure_body(i, carry):
            s, c, k, acc = carry
            k, step_k = jax.random.split(k)
            s, c = _game_step(s, c, step_k, b, K, K_C, p_update_C, p_mut_strategy, p_mut_culture)
            acc = acc + metric_fn(s, c)
            return s, c, k, acc

        acc0 = jnp.zeros((n_metrics,), dtype=jnp.float32)
        _, _, _, acc_final = jax.lax.fori_loop(0, window, measure_body, (s, c, k, acc0))
        return acc_final / float(window)

    return jax.vmap(single_run)(keys)


def run_ensemble_combo(params, group_mode="2group", max_batch_size=None):
    """
    Runs `num_runs` independent simulations for a single parameter dictionary,
    automatically chunking into GPU-friendly batches to avoid OOM for large L.
    Returns a numpy array of shape (num_runs, n_metrics).
    """
    L = int(params["L"])
    steps = int(params["steps"])
    window = int(params["steady_state_window"])
    num_runs = int(params["num_runs"])
    seed = int(params.get("seed", 42) or 42)

    if max_batch_size is None:
        # Heuristic targeting <= ~2.5M grid cells per batch (fits comfortably in 10 GB VRAM)
        max_batch_size = max(1, min(num_runs, int(2_500_000 // max(L * L, 1))))

    master_key = jax.random.PRNGKey(seed)
    all_keys = jax.random.split(master_key, num_runs)

    chunks = []
    for start in range(0, num_runs, max_batch_size):
        sub_keys = all_keys[start:start + max_batch_size]
        res = _run_batch_steady_state(
            sub_keys, L, steps, window, group_mode,
            float(params["initial_coop_ratio"]),
            float(params["b"]),
            float(params["K"]),
            float(params["K_C"]),
            float(params["p_update_C"]),
            float(params["p_mut_strategy"]),
            float(params["p_mut_culture"]),
        )
        chunks.append(np.asarray(res))

    return np.concatenate(chunks, axis=0)


def build_combo_dataframe(per_run_metrics, params, group_mode="2group"):
    """
    Converts (num_runs, n_metrics) array into the exact DataFrame schema expected by `plotting/*.py`
    (avg_<Metric>, sem_<Metric>, chi_<Metric> where chi_O = N * Var(O)).
    """
    names = METRICS_2GROUP_NAMES if group_mode == "2group" else METRICS_4GROUP_NAMES
    num_runs = per_run_metrics.shape[0]
    L = int(params["L"])
    N = float(L * L)

    data = {
        "L": np.full(num_runs, L, dtype=int),
        "b": np.full(num_runs, float(params["b"]), dtype=float),
        "K": np.full(num_runs, float(params["K"]), dtype=float),
        "K_C": np.full(num_runs, float(params["K_C"]), dtype=float),
        "p_update_C": np.full(num_runs, float(params["p_update_C"]), dtype=float),
        "run_id": np.arange(num_runs, dtype=int),
    }

    for j, metric_name in enumerate(names):
        vals = per_run_metrics[:, j]
        data[f"avg_{metric_name}"] = vals
        if num_runs > 1:
            sem = float(np.std(vals, ddof=1) / np.sqrt(num_runs))
            chi = float(N * np.var(vals, ddof=1))
        else:
            sem = 0.0
            chi = 0.0
        data[f"sem_{metric_name}"] = np.full(num_runs, sem, dtype=float)
        data[f"chi_{metric_name}"] = np.full(num_runs, chi, dtype=float)

    return pd.DataFrame(data)


def save_processed_pickle(dfs, output_file):
    combined = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "wb") as f:
        pickle.dump(combined, f)
    print(f"Saved {len(combined)} rows -> {output_file}")
    return combined


@partial(jax.jit, static_argnames=("L", "steps"))
def _run_snapshot_jit(
    key, L, steps,
    initial_coop_ratio, b, K, K_C, p_update_C, p_mut_strategy, p_mut_culture
):
    init_key, loop_key = jax.random.split(key)
    s0, c0 = _init_state(init_key, L, initial_coop_ratio)

    def body(i, carry):
        s, c, k = carry
        k, step_k = jax.random.split(k)
        s, c = _game_step(s, c, step_k, b, K, K_C, p_update_C, p_mut_strategy, p_mut_culture)
        return s, c, k

    s_final, c_final, _ = jax.lax.fori_loop(0, steps, body, (s0, c0, loop_key))
    return s_final, c_final


def run_single_snapshot_jax(params, num_steps, group_mode="2group"):
    """
    Runs a single JAX simulation and returns the (L, L) integer grid state:
      - group_mode == '2group': states 0..3 (Paper Fig. 5)
      - group_mode == '4group': states 0..7 (Paper Fig. A.8)
    """
    L = int(params["L"])
    seed = int(params.get("seed", 42) or 42)
    key = jax.random.PRNGKey(seed)

    s_final, c_final = _run_snapshot_jit(
        key, L, int(num_steps),
        float(params["initial_coop_ratio"]),
        float(params["b"]),
        float(params["K"]),
        float(params["K_C"]),
        float(params["p_update_C"]),
        float(params["p_mut_strategy"]),
        float(params["p_mut_culture"]),
    )
    s_np = np.asarray(s_final)
    c_np = np.asarray(c_final)

    if group_mode == "2group":
        c_bin = (c_np >= 0.5).astype(int)  # 0 or 1
        grid_states = c_bin * 2 + s_np     # 0..3
    else:
        c_bin = np.clip(np.floor(c_np * 4.0).astype(int), 0, 3)  # 0..3
        grid_states = c_bin * 2 + s_np                           # 0..7

    return grid_states
