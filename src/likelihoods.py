"""
Likelihood kernels for the diffusion benchmark filter (Algorithm 1) and the
extended particle filter (Algorithm 2).

Dividend likelihood (benchmark grid filter)
-------------------------------------------
For a state grid point m_j the dividend d_k is distributed as

    d_k | (d_{k-1}, m_j) ~ (1-λ) m_j · Beta(1,20) + λ d_{k-1}

so the density is:

    ν_d(x | d_{k-1}, m_j) = f_{Beta(1,20)}((x - λ d_{k-1}) / ((1-λ) m_j))
                              / ((1 - λ) m_j)

on the support [λ d_{k-1}, λ d_{k-1} + (1-λ) m_j].

Dividend pseudo-likelihood (particle filter)
--------------------------------------------
Gaussian approximation:
    l_d^(i) = N(d_k; d_k^(i), (0.1 d_k^(i))²)

Observation likelihood
----------------------
    l_V^(i) = N(ΔY_{T_k}; ln(V_{T_k}^(i)) + α_y Y_{T_{k-1}}, σ_η²)
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, beta as beta_dist
from config import ModelConfig, BASELINE


# ──────────────────────────────────────────────────────────────────────────────
# Observation likelihood
# ──────────────────────────────────────────────────────────────────────────────

def obs_likelihood_log(
    delta_Y: float,
    log_V: np.ndarray,
    Y_prev: float,
    cfg: ModelConfig = BASELINE,
) -> np.ndarray:
    """
    Log-observation likelihood for a vector of log-asset values.

        log l_V = log N(ΔY; log V + α_y Y_{t-1}, σ_η²)

    Parameters
    ----------
    delta_Y : float
        Observed signal increment ΔY_{T_k}.
    log_V : np.ndarray
        Log-asset values for each particle/grid-point.
    Y_prev : float
        Previous cumulative signal Y_{T_{k-1}}.
    cfg : ModelConfig

    Returns
    -------
    np.ndarray
        Log-likelihoods, shape matching log_V.
    """
    mean = log_V + cfg.alpha_y * Y_prev
    return norm.logpdf(delta_Y, loc=mean, scale=cfg.sigma_eta)


def obs_likelihood(
    delta_Y: float,
    log_V: np.ndarray,
    Y_prev: float,
    cfg: ModelConfig = BASELINE,
) -> np.ndarray:
    """Observation likelihood (not log). See :func:`obs_likelihood_log`."""
    return np.exp(obs_likelihood_log(delta_Y, log_V, Y_prev, cfg))


# ──────────────────────────────────────────────────────────────────────────────
# Dividend likelihood – benchmark grid filter
# ──────────────────────────────────────────────────────────────────────────────

def div_likelihood_grid(
    d_obs: float,
    d_prev: float,
    grid: np.ndarray,
    cfg: ModelConfig = BASELINE,
    eps: float = 1e-30,
) -> np.ndarray:
    """
    Exact Beta-mixture dividend likelihood for the benchmark grid filter.

    For grid point m_j:
        scaled_x = (d_obs - λ d_prev) / ((1-λ) m_j)
        l_d(j) = f_{Beta(1,20)}(scaled_x) / ((1-λ) m_j)

    Parameters
    ----------
    d_obs : float
        Observed dividend d_k.
    d_prev : float
        Previous dividend d_{k-1}.
    grid : np.ndarray
        State grid values m_j.
    cfg : ModelConfig
    eps : float
        Small constant to avoid zero weights.

    Returns
    -------
    np.ndarray
        Likelihood values per grid point.
    """
    lam = cfg.lam
    lo = lam * d_prev
    scale = (1.0 - lam) * grid   # positive for grid > 0

    # Standardised position in [0,1]
    x = (d_obs - lo) / np.where(scale > 0, scale, np.inf)

    # Beta(1, 20) pdf; outside support the density is 0
    lik = np.where(
        (x >= 0.0) & (x <= 1.0) & (scale > 0),
        beta_dist.pdf(x, 1, 20) / np.where(scale > 0, scale, 1.0),
        0.0,
    )
    return np.maximum(lik, eps)


def div_log_likelihood_grid(
    d_obs: float,
    d_prev: float,
    grid: np.ndarray,
    cfg: ModelConfig = BASELINE,
    eps: float = 1e-30,
) -> np.ndarray:
    """Log version of :func:`div_likelihood_grid`."""
    return np.log(div_likelihood_grid(d_obs, d_prev, grid, cfg, eps))


# ──────────────────────────────────────────────────────────────────────────────
# Dividend pseudo-likelihood – particle filter
# ──────────────────────────────────────────────────────────────────────────────

def div_pseudo_likelihood_log(
    d_obs: float,
    d_particles: np.ndarray,
    rel_noise: float = 0.1,
    eps: float = 1e-30,
) -> np.ndarray:
    """
    Gaussian pseudo-likelihood for dividends in the particle filter.

        l_d^(i) = N(d_obs; d_k^(i), (0.1 d_k^(i))²)

    Parameters
    ----------
    d_obs : float
        Observed dividend d_k.
    d_particles : np.ndarray
        Particle dividend draws d_k^(i).
    rel_noise : float
        Relative noise factor (default 0.1).
    eps : float
        Minimum likelihood floor.

    Returns
    -------
    np.ndarray
        Log-likelihoods per particle.
    """
    sigma = rel_noise * np.abs(d_particles)
    sigma = np.maximum(sigma, eps)
    return norm.logpdf(d_obs, loc=d_particles, scale=sigma)


def div_pseudo_likelihood(
    d_obs: float,
    d_particles: np.ndarray,
    rel_noise: float = 0.1,
    eps: float = 1e-30,
) -> np.ndarray:
    """Particle-filter dividend pseudo-likelihood (not log)."""
    return np.exp(div_pseudo_likelihood_log(d_obs, d_particles, rel_noise, eps))
