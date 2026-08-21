"""
Latent-dynamics simulation for the structural credit-risk model under incomplete
information with predictable disclosure jumps.

Model components
----------------
Between announcements:
    V_{t+Δt} = V_t * exp[(μ_V - σ_V²/2)Δt + σ_V √(Δt) Z_t],   Z_t ~ N(0,1)

At each announcement T_n:
    d_n   = λ d_{n-1} + (1-λ) δ_n V_{T_n^-},           δ_n ~ Beta(1, 20)
    A_n   = 1 + β · 1{Y_{T_{n-1}} < ȳ}
    G_n   = -ξ_n V_{T_n^-} A_n,                          ξ_n ~ Beta(2, 8)
    V_{T_n} = V_{T_n^-} + G_n - κ d_n

Observable signal:
    ΔY_{T_n} = ln(V_{T_n}) + α_y Y_{T_{n-1}} + η_n,    η_n ~ N(0, σ_η²)
    Y_{T_n}  = Y_{T_{n-1}} + ΔY_{T_n}

Default: τ = inf{t > 0 : V_t ≤ K_t},  K_t = K_0 (constant when κ = 1)
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from config import ModelConfig, BASELINE


@dataclass
class PathResult:
    """Container for a single simulated path."""
    times: np.ndarray            # shape (n_steps+1,)
    V: np.ndarray                # latent firm value
    K: np.ndarray                # barrier (liability)
    defaulted: np.ndarray        # bool indicator
    tau: float                   # default time (np.inf if no default)
    tau_is_jump: bool            # did default occur at an announcement jump?

    # Announcement-date quantities
    ann_times: List[float]
    dividends: List[float]       # d_n at each T_n
    delta_n: List[float]         # dividend-proportion draws
    xi_n: List[float]            # jump-size draws
    G_n: List[float]             # asset jumps
    A_n: List[float]             # amplification factors

    # Signal
    dY: List[float]              # ΔY_{T_n}
    Y: np.ndarray                # cumulative Y_t  (defined at all times)
    eta_n: List[float]           # observation noise draws

    # Pre-jump values
    V_pre: List[float]           # V_{T_n^-}


def simulate_path(
    cfg: ModelConfig = BASELINE,
    rng: np.random.Generator | None = None,
) -> PathResult:
    """
    Simulate one latent path under the extended predictable-jump model.

    Parameters
    ----------
    cfg : ModelConfig
        Model parameters.
    rng : numpy Generator, optional
        Random generator for reproducibility.

    Returns
    -------
    PathResult
        All path quantities needed downstream.
    """
    if rng is None:
        rng = np.random.default_rng(cfg.seed)

    dt = cfg.dt
    n_steps = int(round(cfg.T_horizon / dt))
    times = np.linspace(0.0, cfg.T_horizon, n_steps + 1)

    all_ann_times = cfg.announcement_times()
    ann_set = set(all_ann_times)

    # ------------------------------------------------------------------ arrays
    V = np.empty(n_steps + 1)
    K = np.full(n_steps + 1, cfg.K_0)   # K_t constant for kappa=1
    defaulted = np.zeros(n_steps + 1, dtype=bool)

    V[0] = cfg.V_0
    Y_curr = cfg.Y_0
    d_curr = cfg.d_0
    Y_path = np.full(n_steps + 1, np.nan)
    Y_path[0] = Y_curr

    # Per-announcement lists
    occurred_ann_times: List[float] = []
    dividends: List[float] = []
    delta_draws: List[float] = []
    xi_draws: List[float] = []
    G_list: List[float] = []
    A_list: List[float] = []
    dY_list: List[float] = []
    eta_list: List[float] = []
    V_pre_list: List[float] = []

    tau = np.inf
    tau_is_jump = False
    ann_idx = 0  # next announcement index

    for i in range(n_steps):
        if defaulted[i]:
            V[i + 1] = V[i]
            Y_path[i + 1] = Y_path[i]
            continue

        t_next = times[i + 1]

        # ---- Brownian diffusion step ----
        Z = rng.standard_normal()
        V_new = V[i] * np.exp(
            (cfg.mu_V - 0.5 * cfg.sigma_V ** 2) * dt + cfg.sigma_V * np.sqrt(dt) * Z
        )

        # ---- Check diffusion default ----
        if V_new <= K[i + 1]:
            tau = t_next
            tau_is_jump = False
            V[i + 1] = V_new
            defaulted[i + 1] = True
            Y_path[i + 1] = Y_curr
            # fill remaining
            V[i + 2:] = V_new
            defaulted[i + 2:] = True
            Y_path[i + 2:] = Y_curr
            break

        V[i + 1] = V_new
        Y_path[i + 1] = Y_curr  # will be updated if announcement

        # ---- Announcement at t_next? ----
        t_next_r = round(t_next, 10)
        if t_next_r in ann_set:
            occurred_ann_times.append(t_next_r)
            V_pre = V[i + 1]
            V_pre_list.append(V_pre)

            # Dividend
            delta = rng.beta(1, 20)
            d_n = cfg.lam * d_curr + (1 - cfg.lam) * delta * V_pre
            delta_draws.append(delta)
            dividends.append(d_n)

            # Amplification
            A = 1.0 + cfg.beta * float(Y_curr < cfg.y_bar)
            A_list.append(A)

            # Jump
            xi = rng.beta(2, 8)
            xi_draws.append(xi)
            G = -xi * V_pre * A
            G_list.append(G)

            # Post-jump asset value
            V_post = V_pre + G - cfg.kappa * d_n
            V_post = max(V_post, cfg.epsilon_floor)
            V[i + 1] = V_post

            # Observation signal (using post-jump V per Algorithm 2 convention)
            eta = rng.normal(0.0, cfg.sigma_eta)
            eta_list.append(eta)
            dY = np.log(V_post) + cfg.alpha_y * Y_curr + eta
            dY_list.append(dY)
            Y_curr = Y_curr + dY
            Y_path[i + 1] = Y_curr
            d_curr = d_n

            # Check jump default
            if V_post <= K[i + 1]:
                tau = t_next_r
                tau_is_jump = True
                defaulted[i + 1] = True
                V[i + 2:] = V_post
                defaulted[i + 2:] = True
                Y_path[i + 2:] = Y_curr
                break

    # Fill any remaining Y_path nans with last value
    for i in range(1, len(Y_path)):
        if np.isnan(Y_path[i]):
            Y_path[i] = Y_path[i - 1]

    return PathResult(
        times=times,
        V=V,
        K=K,
        defaulted=defaulted,
        tau=tau,
        tau_is_jump=tau_is_jump,
        ann_times=occurred_ann_times,
        dividends=dividends,
        delta_n=delta_draws,
        xi_n=xi_draws,
        G_n=G_list,
        A_n=A_list,
        dY=dY_list,
        Y=Y_path,
        eta_n=eta_list,
        V_pre=V_pre_list,
    )


def simulate_benchmark_path(
    cfg: ModelConfig = BASELINE,
    rng: np.random.Generator | None = None,
) -> PathResult:
    """
    Simulate one path under the diffusion-only benchmark model
    (no predictable asset jumps; dividend and signal still generated for
    observation-alignment but jump G_n=0 so asset is pure GBM).

    Parameters
    ----------
    cfg : ModelConfig
        Model parameters.
    rng : numpy Generator, optional
        Random generator.

    Returns
    -------
    PathResult
        Path result with G_n=0, A_n=1 at every announcement.
    """
    if rng is None:
        rng = np.random.default_rng(cfg.seed)

    dt = cfg.dt
    n_steps = int(round(cfg.T_horizon / dt))
    times = np.linspace(0.0, cfg.T_horizon, n_steps + 1)

    all_ann_times_bm = cfg.announcement_times()
    ann_set = set(all_ann_times_bm)

    V = np.empty(n_steps + 1)
    K = np.full(n_steps + 1, cfg.K_0)
    defaulted = np.zeros(n_steps + 1, dtype=bool)
    V[0] = cfg.V_0
    Y_curr = cfg.Y_0
    d_curr = cfg.d_0
    Y_path = np.full(n_steps + 1, np.nan)
    Y_path[0] = Y_curr

    occurred_ann_times_bm: List[float] = []
    dividends: List[float] = []
    delta_draws: List[float] = []
    xi_draws: List[float] = []
    G_list: List[float] = []
    A_list: List[float] = []
    dY_list: List[float] = []
    eta_list: List[float] = []
    V_pre_list: List[float] = []

    tau = np.inf
    tau_is_jump = False

    for i in range(n_steps):
        if defaulted[i]:
            V[i + 1] = V[i]
            Y_path[i + 1] = Y_path[i]
            continue

        t_next = times[i + 1]
        Z = rng.standard_normal()
        V_new = V[i] * np.exp(
            (cfg.mu_V - 0.5 * cfg.sigma_V ** 2) * dt + cfg.sigma_V * np.sqrt(dt) * Z
        )

        if V_new <= K[i + 1]:
            tau = t_next
            V[i + 1] = V_new
            defaulted[i + 1] = True
            V[i + 2:] = V_new
            defaulted[i + 2:] = True
            Y_path[i + 1:] = Y_curr
            break

        V[i + 1] = V_new
        Y_path[i + 1] = Y_curr

        t_next_r = round(t_next, 10)
        if t_next_r in ann_set:
            occurred_ann_times_bm.append(t_next_r)
            V_pre = V[i + 1]
            V_pre_list.append(V_pre)

            # Dividend (same as extended for signal alignment)
            delta = rng.beta(1, 20)
            d_n = cfg.lam * d_curr + (1 - cfg.lam) * delta * V_pre
            delta_draws.append(delta)
            dividends.append(d_n)

            # No jump in benchmark
            G_list.append(0.0)
            A_list.append(1.0)
            xi_draws.append(0.0)

            # Signal based on current (no-jump) V
            eta = rng.normal(0.0, cfg.sigma_eta)
            eta_list.append(eta)
            dY = np.log(V_pre) + cfg.alpha_y * Y_curr + eta
            dY_list.append(dY)
            Y_curr = Y_curr + dY
            Y_path[i + 1] = Y_curr
            d_curr = d_n

    for i in range(1, len(Y_path)):
        if np.isnan(Y_path[i]):
            Y_path[i] = Y_path[i - 1]

    return PathResult(
        times=times,
        V=V,
        K=K,
        defaulted=defaulted,
        tau=tau,
        tau_is_jump=tau_is_jump,
        ann_times=occurred_ann_times_bm,
        dividends=dividends,
        delta_n=delta_draws,
        xi_n=xi_draws,
        G_n=G_list,
        A_n=A_list,
        dY=dY_list,
        Y=Y_path,
        eta_n=eta_list,
        V_pre=V_pre_list,
    )


def simulate_many_paths(
    cfg: ModelConfig = BASELINE,
    use_extended: bool = True,
    n_paths: int | None = None,
    seed: int | None = None,
) -> List[PathResult]:
    """
    Simulate multiple paths.

    Parameters
    ----------
    cfg : ModelConfig
        Model parameters.
    use_extended : bool
        If True, use the predictable-jump model; else use benchmark.
    n_paths : int, optional
        Override path count from cfg.
    seed : int, optional
        Override seed.

    Returns
    -------
    list of PathResult
    """
    n = n_paths if n_paths is not None else cfg.n_paths
    s = seed if seed is not None else cfg.seed
    rng = np.random.default_rng(s)

    sim_fn = simulate_path if use_extended else simulate_benchmark_path
    results = []
    for _ in range(n):
        results.append(sim_fn(cfg, rng))
    return results
