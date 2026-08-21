"""
Filtering algorithms for the structural credit-risk model under incomplete information.

Algorithm 1 – Diffusion-only benchmark grid filter (Frey-Schmidt trinomial grid)
Algorithm 2 – Extended predictable-jump particle filter

Both algorithms consume the same observable stream
    {d_k, ΔY_{T_k}, Y_{T_k}}_{k=1,...}
and return filtered-mean and filtered-variance paths.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

from config import ModelConfig, BASELINE
from src.likelihoods import (
    obs_likelihood_log,
    div_log_likelihood_grid,
    div_pseudo_likelihood_log,
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared result container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FilterResult:
    """Time-indexed filter output."""
    times: np.ndarray             # evaluation times
    mean: np.ndarray              # filtered mean hat_V_t
    variance: np.ndarray          # filtered variance
    std: np.ndarray               # sqrt(variance)
    ann_times: List[float]        # announcement times within horizon
    mean_pre: np.ndarray          # filtered mean just before each announcement
    mean_post: np.ndarray         # filtered mean just after each announcement
    var_pre: np.ndarray
    var_post: np.ndarray
    n_eff: List[float] = field(default_factory=list)   # particle filter only


# ─────────────────────────────────────────────────────────────────────────────
# Helper: systematic resampling
# ─────────────────────────────────────────────────────────────────────────────

def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Systematic resampling.  Returns indices into the current particle array.

    Parameters
    ----------
    weights : np.ndarray
        Normalised weights, shape (N,).
    rng : numpy Generator

    Returns
    -------
    np.ndarray of int
        Resampled indices.
    """
    N = len(weights)
    positions = (rng.uniform() + np.arange(N)) / N
    cumsum = np.cumsum(weights)
    indices = np.searchsorted(cumsum, positions)
    return np.clip(indices, 0, N - 1)


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm 1 – Benchmark diffusion-only grid filter
# ─────────────────────────────────────────────────────────────────────────────

def _trinomial_transition(
    grid: np.ndarray,
    q: np.ndarray,
    dt: float,
    cfg: ModelConfig,
) -> np.ndarray:
    """
    Trinomial (Frey-Schmidt) transition approximation for diffusion on a uniform
    log-spaced grid.  Each mass at grid point j can move to j-1, j, j+1.

    For a log-normal diffusion  dX = (μ_V - σ²/2)dt + σ dW  (X = log V):
        up   prob  p_u = (σ²dt + (μdt)²) / (2h²) + (μdt)/(2h)
        down prob  p_d = (σ²dt + (μdt)²) / (2h²) - (μdt)/(2h)
        mid  prob  p_m = 1 - p_u - p_d
    where h = grid spacing in log-space and μ = μ_V - σ²/2.

    Parameters
    ----------
    grid : np.ndarray
        Asset-value grid (linear space).
    q : np.ndarray
        Current mass (probability weights) on the grid.
    dt : float
        Time step.
    cfg : ModelConfig

    Returns
    -------
    np.ndarray
        Propagated mass.
    """
    M = len(grid)
    log_grid = np.log(grid)
    h = log_grid[1] - log_grid[0]   # uniform in log-space

    mu_x = cfg.mu_V - 0.5 * cfg.sigma_V ** 2   # drift of log V
    var_x = cfg.sigma_V ** 2 * dt
    drift = mu_x * dt

    p_u = (var_x + drift ** 2) / (2 * h ** 2) + drift / (2 * h)
    p_d = (var_x + drift ** 2) / (2 * h ** 2) - drift / (2 * h)
    p_m = 1.0 - p_u - p_d

    # Clamp probabilities
    p_u = max(p_u, 0.0)
    p_d = max(p_d, 0.0)
    p_m = max(p_m, 0.0)
    total = p_u + p_d + p_m
    p_u /= total
    p_d /= total
    p_m /= total

    q_new = np.zeros(M)
    q_new[1:]  += p_u * q[:-1]      # up moves
    q_new[:-1] += p_d * q[1:]       # down moves
    q_new      += p_m * q            # stay
    return q_new


def run_benchmark_filter(
    ann_times: List[float],
    dividends: List[float],
    dY_obs: List[float],
    Y_obs: List[float],   # cumulative Y at each ann time
    cfg: ModelConfig = BASELINE,
    full_times: np.ndarray | None = None,
) -> FilterResult:
    """
    Algorithm 1: Diffusion-only benchmark grid filter.

    Parameters
    ----------
    ann_times : list of float
        Scheduled announcement times.
    dividends : list of float
        Observed dividends d_k at each T_k.
    dY_obs : list of float
        Observed signal increments ΔY_{T_k}.
    Y_obs : list of float
        Cumulative Y_{T_k} after each announcement.
    cfg : ModelConfig
    full_times : np.ndarray, optional
        Dense time grid for between-announcement filter output.
        If None, only announcement-date quantities are returned.

    Returns
    -------
    FilterResult
    """
    # Build log-uniform grid on [V_lo, V_hi]
    M = cfg.M_grid
    grid = np.exp(np.linspace(np.log(cfg.V_grid_lo), np.log(cfg.V_grid_hi), M))
    K = cfg.K_0

    # Initialise: point mass at grid point closest to V_0
    q = np.zeros(M)
    idx0 = np.argmin(np.abs(grid - cfg.V_0))
    q[idx0] = 1.0

    dt = cfg.dt
    n_steps = int(round(cfg.T_horizon / dt))
    if full_times is None:
        full_times = np.linspace(0.0, cfg.T_horizon, n_steps + 1)

    ann_set = {round(t, 10): i for i, t in enumerate(ann_times)}
    n_ann = len(ann_times)

    # Storage
    mean_path = np.empty(len(full_times))
    var_path = np.empty(len(full_times))
    mean_path[0] = cfg.V_0
    var_path[0] = 0.0

    mean_pre = np.zeros(n_ann)
    mean_post = np.zeros(n_ann)
    var_pre = np.zeros(n_ann)
    var_post = np.zeros(n_ann)

    d_prev = cfg.d_0
    Y_prev = cfg.Y_0
    step_counter = 0

    for i, t_next in enumerate(full_times[1:], start=1):
        # ---- Diffusion propagation ----
        q = _trinomial_transition(grid, q, dt, cfg)

        # ---- Remove barrier crossers ----
        q[grid <= K] = 0.0
        s = q.sum()
        if s > 0:
            q /= s

        t_next_r = round(t_next, 10)

        # ---- Announcement update ----
        if t_next_r in ann_set:
            k = ann_set[t_next_r]
            d_k = dividends[k]
            dY_k = dY_obs[k]
            Y_k = Y_obs[k]

            # Pre-announcement moments
            mean_pre[k] = np.dot(q, grid)
            var_pre[k] = np.dot(q, (grid - mean_pre[k]) ** 2)

            # Dividend likelihood (exact Beta)
            log_ld = div_log_likelihood_grid(d_k, d_prev, grid, cfg)

            # Observation likelihood
            log_lY = obs_likelihood_log(dY_k, np.log(grid), Y_prev, cfg)

            # Combined log-weight update
            log_w = np.log(q + 1e-300) + log_ld + log_lY
            log_w -= log_w.max()
            q_new = np.exp(log_w)
            s = q_new.sum()
            if s > 0:
                q = q_new / s
            else:
                q = np.ones(M) / M   # weight collapse fallback

            # Remove barrier again after update
            q[grid <= K] = 0.0
            s = q.sum()
            if s > 0:
                q /= s

            # Post-announcement moments
            mean_post[k] = np.dot(q, grid)
            var_post[k] = np.dot(q, (grid - mean_post[k]) ** 2)

            d_prev = d_k
            Y_prev = Y_k

        mean_path[i] = np.dot(q, grid)
        var_path[i] = np.dot(q, (grid - mean_path[i]) ** 2)

    return FilterResult(
        times=full_times,
        mean=mean_path,
        variance=var_path,
        std=np.sqrt(np.maximum(var_path, 0.0)),
        ann_times=ann_times,
        mean_pre=mean_pre,
        mean_post=mean_post,
        var_pre=var_pre,
        var_post=var_post,
        n_eff=[],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm 2 – Extended predictable-jump particle filter
# ─────────────────────────────────────────────────────────────────────────────

def run_particle_filter(
    ann_times: List[float],
    dividends: List[float],
    dY_obs: List[float],
    Y_obs: List[float],
    cfg: ModelConfig = BASELINE,
    rng: np.random.Generator | None = None,
    full_times: np.ndarray | None = None,
    forced_sentiment_negative: bool = False,
) -> FilterResult:
    """
    Algorithm 2: Extended predictable-jump particle filter.

    Parameters
    ----------
    ann_times : list of float
        Scheduled announcement times.
    dividends : list of float
        Observed dividends d_k at each T_k.
    dY_obs : list of float
        Observed signal increments ΔY_{T_k}.
    Y_obs : list of float
        Cumulative Y_{T_k} after each announcement.
    cfg : ModelConfig
    rng : numpy Generator, optional
    full_times : np.ndarray, optional
        Dense time grid for output.
    forced_sentiment_negative : bool
        If True, force A_n = 1 + beta at every announcement
        (simulates always-negative sentiment for scenario analysis).

    Returns
    -------
    FilterResult
    """
    if rng is None:
        rng = np.random.default_rng(cfg.seed + 1)

    N = cfg.N_particles
    dt = cfg.dt
    K = cfg.K_0

    n_steps = int(round(cfg.T_horizon / dt))
    if full_times is None:
        full_times = np.linspace(0.0, cfg.T_horizon, n_steps + 1)

    ann_set = {round(t, 10): i for i, t in enumerate(ann_times)}
    n_ann = len(ann_times)

    # Initialise particles in log-space: X_0^(i) ~ N(ln V_0, 0.05²)
    X = rng.normal(np.log(cfg.V_0), 0.05, size=N)
    w = np.full(N, 1.0 / N)
    alive = np.ones(N, dtype=bool)    # particles not yet defaulted

    d_prev_p = np.full(N, cfg.d_0)   # per-particle dividend state
    Y_prev = cfg.Y_0

    mean_path = np.empty(len(full_times))
    var_path = np.empty(len(full_times))
    n_eff_list: List[float] = []

    V_init = np.exp(X)
    mean_path[0] = np.dot(w, V_init)
    var_path[0] = np.dot(w, (V_init - mean_path[0]) ** 2)

    mean_pre = np.zeros(n_ann)
    mean_post = np.zeros(n_ann)
    var_pre = np.zeros(n_ann)
    var_post = np.zeros(n_ann)

    mu_drift = (cfg.mu_V - 0.5 * cfg.sigma_V ** 2) * dt
    sig_step = cfg.sigma_V * np.sqrt(dt)

    for i, t_next in enumerate(full_times[1:], start=1):
        # ---- Between-announcement diffusion propagation ----
        Z = rng.standard_normal(N)
        X += mu_drift + sig_step * Z

        # Zero weights for defaulted particles
        V = np.exp(X)
        newly_defaulted = alive & (V <= K)
        alive[newly_defaulted] = False
        w[newly_defaulted] = 0.0

        t_next_r = round(t_next, 10)

        # ---- Announcement update ----
        if t_next_r in ann_set:
            k = ann_set[t_next_r]
            d_k = dividends[k]
            dY_k = dY_obs[k]
            Y_k = Y_obs[k]

            V_pre_p = np.exp(X)

            # Pre-announcement moments (using current weights)
            w_sum = w.sum()
            if w_sum > 0:
                w_norm = w / w_sum
            else:
                w_norm = np.full(N, 1.0 / N)
            mean_pre[k] = np.dot(w_norm, V_pre_p)
            var_pre[k] = np.dot(w_norm, (V_pre_p - mean_pre[k]) ** 2)

            # Dividend draw per particle
            delta_p = rng.beta(1, 20, size=N)
            d_part = cfg.lam * d_prev_p + (1 - cfg.lam) * delta_p * V_pre_p

            # Amplification (scalar, broadcast over particles)
            if forced_sentiment_negative:
                A = 1.0 + cfg.beta
            else:
                A = 1.0 + cfg.beta * float(Y_prev < cfg.y_bar)

            # Jump
            xi = rng.beta(2, 8, size=N)
            G = -xi * V_pre_p * A

            # Post-jump asset value
            V_post = V_pre_p + G - cfg.kappa * d_part
            V_post = np.maximum(V_post, cfg.epsilon_floor)
            X_post = np.log(V_post)

            # Check post-jump default
            post_default = alive & (V_post <= K)
            alive[post_default] = False
            w[post_default] = 0.0

            X = X_post

            # ---- Likelihood update ----
            # Observation likelihood
            log_lV = obs_likelihood_log(dY_k, X, Y_prev, cfg)
            # Dividend pseudo-likelihood
            log_ld = div_pseudo_likelihood_log(d_k, d_part)

            log_w_update = log_lV + log_ld
            # zero-weight dead particles
            log_w_update[~alive] = -np.inf

            log_w_raw = np.log(w + 1e-300) + log_w_update
            # Normalise in log-space for stability
            log_w_raw -= log_w_raw[alive].max() if alive.any() else 0.0
            w_new = np.where(alive, np.exp(log_w_raw), 0.0)
            s = w_new.sum()
            if s > 0:
                w = w_new / s
            else:
                # Weight collapse: reset uniformly over alive
                if alive.any():
                    w = np.where(alive, 1.0 / alive.sum(), 0.0)
                else:
                    w = np.full(N, 1.0 / N)

            # Update per-particle dividend
            d_prev_p = d_part

            # Effective sample size
            n_eff = 1.0 / (np.sum(w ** 2) + 1e-300)
            n_eff_list.append(n_eff)

            # Resample if N_eff < N * threshold
            # Use the full weight vector (dead particles already have w=0),
            # so systematic_resample draws exactly N particles and size is preserved.
            if n_eff < cfg.N_particles * cfg.resample_threshold and alive.any():
                chosen = systematic_resample(w, rng)   # shape (N,)
                X = X[chosen]
                d_prev_p = d_prev_p[chosen]
                alive = alive[chosen]
                n_alive_after = alive.sum()
                if n_alive_after > 0:
                    w = np.where(alive, 1.0 / n_alive_after, 0.0)
                else:
                    w = np.full(N, 1.0 / N)

            # Post-announcement moments
            V_curr = np.exp(X)
            mean_post[k] = np.dot(w, V_curr)
            var_post[k] = np.dot(w, (V_curr - mean_post[k]) ** 2)

            Y_prev = Y_k

        # Store path moments
        V_curr = np.exp(X)
        mean_path[i] = np.dot(w, V_curr)
        var_path[i] = np.dot(w, (V_curr - mean_path[i]) ** 2)

    return FilterResult(
        times=full_times,
        mean=mean_path,
        variance=var_path,
        std=np.sqrt(np.maximum(var_path, 0.0)),
        ann_times=ann_times,
        mean_pre=mean_pre,
        mean_post=mean_post,
        var_pre=var_pre,
        var_post=var_post,
        n_eff=n_eff_list,
    )
