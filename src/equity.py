"""
Partial-information equity valuation for the structural credit-risk model.

Equity payoff at maturity T:
    E(V_T) = max(V_T - K_T, 0)

Partial-information equity value at time t < T:
    S_t^H = 1{τ > t} · Σ_i w_i^(t) · E[e^{-r(T-t)} max(V_T^(i) - K_T, 0)]

where the inner expectation is estimated by nested Monte Carlo propagation
from each particle's current state V_t^(i).

For efficiency we use a precomputed continuation-value function via
least-squares Monte Carlo (Longstaff-Schwartz basis regression) over a
fixed time-state grid, then integrate over the filter distribution.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, List

from config import ModelConfig, BASELINE
from src.model import PathResult


# ─────────────────────────────────────────────────────────────────────────────
# Black-Scholes call formula (full-information benchmark)
# ─────────────────────────────────────────────────────────────────────────────

def bs_call(
    V: float | np.ndarray,
    K: float,
    r: float,
    sigma: float,
    T: float,
) -> float | np.ndarray:
    """
    Black-Scholes call price for equity (treated as a call on firm value).

    Parameters
    ----------
    V : float or array
        Current firm value.
    K : float
        Strike (liability / default barrier).
    r : float
        Risk-free rate.
    sigma : float
        Firm-value volatility.
    T : float
        Time to maturity.

    Returns
    -------
    float or array
        Call price.
    """
    from scipy.stats import norm

    if T <= 0:
        return np.maximum(V - K, 0.0)

    d1 = (np.log(V / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return V * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


# ─────────────────────────────────────────────────────────────────────────────
# Monte-Carlo continuation value
# ─────────────────────────────────────────────────────────────────────────────

def mc_continuation_value(
    V_start: np.ndarray,
    K_barrier: float,
    T_remaining: float,
    K_strike: float,
    cfg: ModelConfig = BASELINE,
    n_inner: int = 200,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Estimate discounted expected equity payoff by nested Monte Carlo.

    For each starting value V_start[i], simulate n_inner paths of duration
    T_remaining and average the discounted payoff max(V_T - K_strike, 0)
    conditional on no default.

    Parameters
    ----------
    V_start : np.ndarray
        Starting asset values (one per particle/state), shape (N,).
    K_barrier : float
        Default barrier value.
    T_remaining : float
        Time to maturity from current evaluation time.
    K_strike : float
        Strike for equity claim (usually K_0).
    cfg : ModelConfig
    n_inner : int
        Number of inner paths per start state.
    rng : numpy Generator, optional

    Returns
    -------
    np.ndarray
        Estimated equity continuation values, shape (N,).
    """
    if rng is None:
        rng = np.random.default_rng(cfg.seed + 99)

    if T_remaining <= 0.0:
        return np.maximum(V_start - K_strike, 0.0) * np.exp(-cfg.r * 0.0)

    n_steps = max(1, int(round(T_remaining / cfg.dt)))
    dt_inner = T_remaining / n_steps
    mu_drift = (cfg.mu_V - 0.5 * cfg.sigma_V ** 2) * dt_inner
    sig_step = cfg.sigma_V * np.sqrt(dt_inner)

    N = len(V_start)
    cont_vals = np.zeros(N)

    # Vectorise over inner paths
    log_V = np.log(np.maximum(V_start, cfg.epsilon_floor))  # (N,)
    log_V_rep = np.tile(log_V[:, None], (1, n_inner))       # (N, n_inner)
    alive = np.ones((N, n_inner), dtype=bool)

    for _ in range(n_steps):
        Z = rng.standard_normal((N, n_inner))
        log_V_rep += mu_drift + sig_step * Z
        V_rep = np.exp(log_V_rep)
        alive &= (V_rep > K_barrier)

    payoff = np.where(alive, np.maximum(np.exp(log_V_rep) - K_strike, 0.0), 0.0)
    disc = np.exp(-cfg.r * T_remaining)
    cont_vals = disc * payoff.mean(axis=1)
    return cont_vals


def partial_info_equity(
    filter_weights: np.ndarray,
    filter_V: np.ndarray,
    K_barrier: float,
    T_remaining: float,
    K_strike: float,
    cfg: ModelConfig = BASELINE,
    n_inner: int = 200,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Compute partial-information equity S_t^H = Σ_i w_i · E[e^{-r(T-t)} (V_T-K)^+ | V_t^(i)].

    Parameters
    ----------
    filter_weights : np.ndarray
        Normalised particle weights.
    filter_V : np.ndarray
        Particle asset values.
    K_barrier : float
        Default barrier.
    T_remaining : float
        Remaining time to maturity.
    K_strike : float
        Equity strike (liability level).
    cfg : ModelConfig
    n_inner : int
        Inner Monte Carlo samples.
    rng : numpy Generator, optional

    Returns
    -------
    float
        Partial-information equity value.
    """
    cont = mc_continuation_value(
        filter_V, K_barrier, T_remaining, K_strike, cfg, n_inner, rng
    )
    return float(np.dot(filter_weights, cont))


def equity_path_approximation(
    particle_V: np.ndarray,
    particle_w: np.ndarray,
    T_remaining: float,
    cfg: ModelConfig = BASELINE,
) -> float:
    """
    Fast approximation: apply BS call to each particle's current asset value,
    then average with weights.  Ignores jump risk in remaining horizon but
    captures the current information state efficiently.

    Parameters
    ----------
    particle_V : np.ndarray
        Particle asset values.
    particle_w : np.ndarray
        Particle weights.
    T_remaining : float
        Time to maturity.
    cfg : ModelConfig

    Returns
    -------
    float
        Approximate partial-information equity value.
    """
    if T_remaining <= 0.0:
        return float(np.dot(particle_w, np.maximum(particle_V - cfg.K_0, 0.0)))

    call_vals = bs_call(particle_V, cfg.K_0, cfg.r, cfg.sigma_V, T_remaining)
    return float(np.dot(particle_w, call_vals))


def equity_ts_from_filter(
    path: "PathResult",
    filter_res: "FilterResult",
    T_maturity: float = 1.0,
    cfg: ModelConfig = BASELINE,
    use_bs_approx: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute equity time series along a path using the filtered distribution.

    Parameters
    ----------
    path : PathResult
        Simulated latent path.
    filter_res : FilterResult
        Filter result (mean/variance only; for BS approx this suffices).
    T_maturity : float
        Equity maturity.
    cfg : ModelConfig
    use_bs_approx : bool
        If True, use BS approximation from filtered mean; else would need particles.

    Returns
    -------
    (times, equity_values) tuple
    """
    times = filter_res.times
    equity = np.zeros(len(times))

    for i, t in enumerate(times):
        if t > T_maturity:
            break
        if path.defaulted[min(i, len(path.defaulted) - 1)]:
            equity[i] = 0.0
            continue
        T_rem = T_maturity - t
        V_hat = filter_res.mean[i]
        equity[i] = bs_call(V_hat, cfg.K_0, cfg.r, cfg.sigma_V, T_rem)

    return times, equity
