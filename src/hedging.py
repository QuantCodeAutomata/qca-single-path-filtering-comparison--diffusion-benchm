"""
Local risk-minimizing hedge ratio under incomplete information (Proposition 5.10).

The Galtchouk-Kunita-Watanabe hedge ratio at each announcement T_n is:

    ζ_{T_n}^j = e^{-r(T - 2T_n)} · Cov_π(J^H, J^S) / Var_π(J^S)

where:
    J^H(v, ξ) = u(T_n, v + G̃(v, Y, ξ)) − u(T_n, v)
    J^S(v, ξ) = S(T_n, v + G̃(v, Y, ξ), ...) − S(T_n, v, ...)
    G̃(v, Y, ξ) = G(v, Y, ξ) − κ d_{T_n^-}
    G(v, Y, ξ)  = -ξ v A(Y)

The covariance and variance are taken over the pre-announcement posterior π
and integrated over ξ ~ Beta(2,8) via Monte Carlo.

For the claim H = (V_T - 1.5 K_0)^+ the continuation value u(t, v) is
approximated by Black-Scholes with strike 1.5 K_0.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple

from config import ModelConfig, BASELINE
from src.equity import bs_call


# ─────────────────────────────────────────────────────────────────────────────
# Claim / equity continuation values (BS approximations)
# ─────────────────────────────────────────────────────────────────────────────

def claim_value(
    V: np.ndarray,
    t: float,
    T: float,
    cfg: ModelConfig,
    K_claim_factor: float = 1.5,
) -> np.ndarray:
    """
    BS approximation of the claim u(t, v) = E[e^{-r(T-t)} (V_T - 1.5K_0)^+ | V_t=v].

    Parameters
    ----------
    V : np.ndarray
        Asset values.
    t : float
        Current time.
    T : float
        Claim maturity.
    cfg : ModelConfig
    K_claim_factor : float
        Strike = K_claim_factor * K_0.

    Returns
    -------
    np.ndarray
    """
    T_rem = T - t
    K_str = K_claim_factor * cfg.K_0
    return bs_call(V, K_str, cfg.r, cfg.sigma_V, T_rem)


def equity_value(
    V: np.ndarray,
    t: float,
    T: float,
    cfg: ModelConfig,
) -> np.ndarray:
    """
    BS approximation of equity S(t, v) = E[e^{-r(T-t)} (V_T - K_0)^+ | V_t=v].

    Parameters
    ----------
    V : np.ndarray
        Asset values.
    t : float
        Current time.
    T : float
        Equity maturity.
    cfg : ModelConfig

    Returns
    -------
    np.ndarray
    """
    T_rem = T - t
    return bs_call(V, cfg.K_0, cfg.r, cfg.sigma_V, T_rem)


# ─────────────────────────────────────────────────────────────────────────────
# Jump operator G̃
# ─────────────────────────────────────────────────────────────────────────────

def compute_post_jump_V(
    V_pre: np.ndarray,
    xi: np.ndarray,
    Y_prev: float,
    d_prev: float,
    cfg: ModelConfig,
) -> np.ndarray:
    """
    Compute post-jump asset value for particles given xi draws.

    G̃(v, Y, ξ) = -ξ v A(Y) − κ d_{T_n^-}
    V_post = v + G̃

    Parameters
    ----------
    V_pre : np.ndarray
        Pre-jump particle asset values.
    xi : np.ndarray
        Jump-size draws, same shape as V_pre.
    Y_prev : float
        Previous cumulative signal.
    d_prev : float
        Previous dividend d_{T_{n-1}}.
    cfg : ModelConfig

    Returns
    -------
    np.ndarray
        Post-jump asset values.
    """
    A = 1.0 + cfg.beta * float(Y_prev < cfg.y_bar)
    G = -xi * V_pre * A
    V_post = V_pre + G - cfg.kappa * d_prev
    return np.maximum(V_post, cfg.epsilon_floor)


# ─────────────────────────────────────────────────────────────────────────────
# Hedge ratio at an announcement date
# ─────────────────────────────────────────────────────────────────────────────

def gkw_hedge_ratio(
    t_ann: float,
    T: float,
    particle_V: np.ndarray,
    particle_w: np.ndarray,
    Y_prev: float,
    d_prev: float,
    cfg: ModelConfig = BASELINE,
    n_xi: int = 500,
    rng: np.random.Generator | None = None,
    K_claim_factor: float = 1.5,
) -> Tuple[float, float, float]:
    """
    Compute the GKW local risk-minimizing hedge ratio at announcement T_n.

        ζ = e^{-r(T - 2t)} · Cov_π(J^H, J^S) / Var_π(J^S)

    Uses particle approximation of the posterior π_{T_n^-} and Monte Carlo
    integration over ξ ~ Beta(2, 8).

    Parameters
    ----------
    t_ann : float
        Announcement time T_n.
    T : float
        Claim maturity.
    particle_V : np.ndarray
        Pre-announcement particle asset values.
    particle_w : np.ndarray
        Pre-announcement particle weights.
    Y_prev : float
        Cumulative signal Y_{T_{n-1}}.
    d_prev : float
        Dividend d_{T_{n-1}}.
    cfg : ModelConfig
    n_xi : int
        Number of ξ draws per particle for integration.
    rng : numpy Generator, optional
    K_claim_factor : float
        Claim strike as multiple of K_0.

    Returns
    -------
    (zeta, cov_JH_JS, var_JS) tuple
    """
    if rng is None:
        rng = np.random.default_rng(cfg.seed + 200)

    N = len(particle_V)
    xi_draws = rng.beta(2, 8, size=(N, n_xi))   # (N, n_xi)

    # Tile V for integration: (N, n_xi)
    V_pre_rep = np.tile(particle_V[:, None], (1, n_xi))

    # Post-jump V for each particle and xi draw
    A = 1.0 + cfg.beta * float(Y_prev < cfg.y_bar)
    G = -xi_draws * V_pre_rep * A
    V_post = V_pre_rep + G - cfg.kappa * d_prev
    V_post = np.maximum(V_post, cfg.epsilon_floor)

    # Claim and equity changes
    u_pre = claim_value(particle_V, t_ann, T, cfg, K_claim_factor)  # (N,)
    u_post = claim_value(V_post.ravel(), t_ann, T, cfg, K_claim_factor).reshape(N, n_xi)
    JH = u_post - u_pre[:, None]        # (N, n_xi)

    S_pre = equity_value(particle_V, t_ann, T, cfg)  # (N,)
    S_post = equity_value(V_post.ravel(), t_ann, T, cfg).reshape(N, n_xi)
    JS = S_post - S_pre[:, None]        # (N, n_xi)

    # Average over xi for each particle (E_{ξ}[J^H | v] and E_{ξ}[J^S | v])
    EJH = JH.mean(axis=1)  # (N,)
    EJS = JS.mean(axis=1)  # (N,)

    # Weighted moments over π
    w = particle_w
    mean_JH = np.dot(w, EJH)
    mean_JS = np.dot(w, EJS)

    cov_JH_JS = np.dot(w, EJH * EJS) - mean_JH * mean_JS
    var_JS = np.dot(w, EJS ** 2) - mean_JS ** 2

    if abs(var_JS) < 1e-12:
        zeta = 0.0
    else:
        zeta = np.exp(-cfg.r * (T - 2 * t_ann)) * cov_JH_JS / var_JS

    return float(zeta), float(cov_JH_JS), float(var_JS)


def full_info_hedge_ratio(
    t_ann: float,
    T: float,
    V_true: float,
    Y_prev: float,
    d_prev: float,
    cfg: ModelConfig = BASELINE,
    n_xi: int = 500,
    rng: np.random.Generator | None = None,
    K_claim_factor: float = 1.5,
) -> float:
    """
    Full-information hedge ratio: same formula but with a degenerate posterior
    concentrated at the true latent asset value.

    Parameters
    ----------
    t_ann : float
        Announcement time.
    T : float
        Claim maturity.
    V_true : float
        True (known) latent asset value.
    Y_prev, d_prev, cfg, n_xi, rng, K_claim_factor : see :func:`gkw_hedge_ratio`.

    Returns
    -------
    float
        Full-information hedge ratio.
    """
    w_single = np.array([1.0])
    V_single = np.array([V_true])
    zeta, _, _ = gkw_hedge_ratio(
        t_ann, T, V_single, w_single, Y_prev, d_prev, cfg, n_xi, rng, K_claim_factor
    )
    return zeta
