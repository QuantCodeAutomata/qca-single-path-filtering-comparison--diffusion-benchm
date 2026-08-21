"""
Credit-spread term structure computation via Monte Carlo simulation.

Survival probability:  p(0, T) = fraction of paths surviving to T.
Zero-recovery spread:  s(0, T) = -(1/T) ln p(0, T)   [annualised, in decimals]
                       s_bps   = s(0, T) * 10_000      [basis points]
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple

from config import ModelConfig, BASELINE


# ─────────────────────────────────────────────────────────────────────────────
# Single-path default-time simulator (vectorised over paths)
# ─────────────────────────────────────────────────────────────────────────────

def simulate_default_times(
    cfg: ModelConfig = BASELINE,
    n_paths: int = 50_000,
    T_max: float = 5.0,
    use_extended: bool = True,
    forced_negative: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Simulate default times for many paths under the specified model.

    Memory-efficient: processes one path at a time and records only default time.

    Parameters
    ----------
    cfg : ModelConfig
        Model parameters.
    n_paths : int
        Number of Monte Carlo paths.
    T_max : float
        Maximum simulation horizon.
    use_extended : bool
        If True use the predictable-jump model; if False use diffusion-only.
    forced_negative : bool
        If True, A_n = 1 + beta (always negative sentiment).
    rng : numpy Generator, optional

    Returns
    -------
    np.ndarray
        Default times (np.inf for paths that survive), shape (n_paths,).
    """
    if rng is None:
        rng = np.random.default_rng(cfg.seed)

    dt = cfg.dt
    n_steps = int(round(T_max / dt))
    times = np.linspace(0.0, T_max, n_steps + 1)
    K = cfg.K_0

    # Announcement schedule within T_max
    ann_step = cfg.announcement_step
    ann_times_set = set()
    t = ann_step
    while t <= T_max + 1e-12:
        ann_times_set.add(round(t, 10))
        t += ann_step

    default_times = np.full(n_paths, np.inf)

    for path_idx in range(n_paths):
        V = cfg.V_0
        d_curr = cfg.d_0
        Y_curr = cfg.Y_0
        tau = np.inf

        for i in range(n_steps):
            t_next = times[i + 1]
            Z = rng.standard_normal()
            V_new = V * np.exp(
                (cfg.mu_V - 0.5 * cfg.sigma_V ** 2) * dt
                + cfg.sigma_V * np.sqrt(dt) * Z
            )

            if V_new <= K:
                tau = t_next
                break

            V = V_new
            t_next_r = round(t_next, 10)

            if use_extended and t_next_r in ann_times_set:
                # Dividend
                delta = rng.beta(1, 20)
                d_n = cfg.lam * d_curr + (1 - cfg.lam) * delta * V

                # Amplification
                if forced_negative:
                    A = 1.0 + cfg.beta
                else:
                    A = 1.0 + cfg.beta * float(Y_curr < cfg.y_bar)

                # Jump
                xi = rng.beta(2, 8)
                G = -xi * V * A
                V_post = max(V + G - cfg.kappa * d_n, cfg.epsilon_floor)

                if V_post <= K:
                    tau = t_next_r
                    break

                # Update signal
                eta = rng.normal(0.0, cfg.sigma_eta)
                dY = np.log(V_post) + cfg.alpha_y * Y_curr + eta
                Y_curr += dY
                d_curr = d_n
                V = V_post

            elif not use_extended and t_next_r in ann_times_set:
                # Benchmark: dividend and signal but no jump
                delta = rng.beta(1, 20)
                d_n = cfg.lam * d_curr + (1 - cfg.lam) * delta * V
                eta = rng.normal(0.0, cfg.sigma_eta)
                dY = np.log(V) + cfg.alpha_y * Y_curr + eta
                Y_curr += dY
                d_curr = d_n

        default_times[path_idx] = tau

    return default_times


def survival_probability(
    default_times: np.ndarray,
    maturities: np.ndarray,
) -> np.ndarray:
    """
    Estimate survival probabilities at given maturities.

    Parameters
    ----------
    default_times : np.ndarray
        Default times per path (np.inf = survived).
    maturities : np.ndarray
        Target maturities.

    Returns
    -------
    np.ndarray
        Survival probabilities, shape = maturities.shape.
    """
    n = len(default_times)
    return np.array([(default_times > T).sum() / n for T in maturities])


def credit_spread_bps(
    survival_probs: np.ndarray,
    maturities: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Convert survival probabilities to zero-recovery credit spreads in bps.

    s(0, T) = -(1/T) ln p(0, T)   × 10,000 bps

    Parameters
    ----------
    survival_probs : np.ndarray
        Survival probabilities.
    maturities : np.ndarray
        Maturities.
    eps : float
        Minimum survival probability to avoid log(0).

    Returns
    -------
    np.ndarray
        Credit spreads in basis points.
    """
    p = np.maximum(survival_probs, eps)
    spreads = -np.log(p) / np.maximum(maturities, eps)
    return spreads * 10_000.0


def term_structure(
    cfg: ModelConfig = BASELINE,
    n_paths: int = 50_000,
    maturities: np.ndarray | None = None,
    use_extended: bool = True,
    forced_negative: bool = False,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the full credit-spread term structure.

    Parameters
    ----------
    cfg : ModelConfig
    n_paths : int
        Number of Monte Carlo paths.
    maturities : np.ndarray, optional
        Maturities grid (years). Defaults to 0.25 to 5.0 in 0.25 steps.
    use_extended : bool
    forced_negative : bool
    rng : numpy Generator, optional

    Returns
    -------
    (maturities, survival_probs, spreads_bps) tuple
    """
    if maturities is None:
        maturities = np.round(np.arange(0.25, 5.25, 0.25), 10)

    T_max = float(maturities.max())
    tau = simulate_default_times(cfg, n_paths, T_max, use_extended, forced_negative, rng)
    surv = survival_probability(tau, maturities)
    spreads = credit_spread_bps(surv, maturities)
    return maturities, surv, spreads
