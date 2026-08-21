"""
Experiment 6 – Hedging with Predictable Disclosure Jumps: GKW Hedge Ratio

Computes the local risk-minimizing hedge ratio at each announcement date
using the Galtchouk-Kunita-Watanabe decomposition under incomplete information
(Proposition 5.10).

Claim: H = (V_T - 1.5 K_0)^+,  T = 1 year.

Compares:
(a) Incomplete-information (particle-filter) hedge
(b) Full-information hedge
(c) Diffusion-benchmark hedge (no jumps)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import ModelConfig, BASELINE
from src.model import simulate_path, simulate_benchmark_path
from src.filters import run_benchmark_filter, run_particle_filter
from src.hedging import gkw_hedge_ratio, full_info_hedge_ratio


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

T_CLAIM = 1.0      # claim maturity
K_CLAIM_FACTOR = 1.5


def run_exp6(cfg: ModelConfig = BASELINE, seed: int = 42) -> dict:
    """
    Run experiment 6: GKW hedge ratio comparison on a single path.

    Parameters
    ----------
    cfg : ModelConfig
    seed : int

    Returns
    -------
    dict with hedge ratios and residual error metrics.
    """
    print("[Exp 6] Simulating path and running filters ...")
    rng = np.random.default_rng(seed)
    path = simulate_path(cfg, rng)

    ann_times = path.ann_times
    dividends = path.dividends
    dY_obs = path.dY
    Y_cum = cfg.Y_0
    Y_obs = []
    for dy in dY_obs:
        Y_cum += dy
        Y_obs.append(Y_cum)

    # Filter the path (extended particle filter for incomplete-info hedge)
    rng_pf = np.random.default_rng(seed + 5)
    ext_filt = run_particle_filter(
        ann_times, dividends, dY_obs, Y_obs, cfg,
        rng=rng_pf, full_times=path.times
    )

    # Benchmark filter (for benchmark hedge)
    bench_filt = run_benchmark_filter(
        ann_times, dividends, dY_obs, Y_obs, cfg,
        full_times=path.times
    )

    # ---- Compute hedge ratios at each announcement within [0, T_CLAIM] ----
    ann_within = [t for t in ann_times if t <= T_CLAIM + 1e-9]
    n_ann = len(ann_within)

    zeta_ii = np.zeros(n_ann)     # incomplete-information hedge
    zeta_fi = np.zeros(n_ann)     # full-information hedge
    zeta_bm = np.zeros(n_ann)     # benchmark hedge

    rng_h = np.random.default_rng(seed + 100)

    for k, t_ann in enumerate(ann_within):
        ann_idx = int(np.argmin(np.abs(path.times - t_ann)))
        Y_prev_k = float(path.Y[max(ann_idx - 1, 0)])
        d_prev_k = dividends[k - 1] if k > 0 else cfg.d_0

        # Pre-announcement particle state
        # Use particles just before announcement update; approximate with post-filter means
        # and a spread around the filtered mean
        filt_mean = ext_filt.mean_pre[k]
        filt_std  = np.sqrt(max(ext_filt.var_pre[k], 1.0))
        N_approx = 200
        V_particles = np.maximum(
            np.random.default_rng(seed + k * 999).normal(filt_mean, filt_std, N_approx),
            cfg.epsilon_floor
        )
        w_particles = np.full(N_approx, 1.0 / N_approx)

        zeta_ii[k], _, _ = gkw_hedge_ratio(
            t_ann, T_CLAIM, V_particles, w_particles,
            Y_prev_k, d_prev_k, cfg,
            n_xi=300, rng=rng_h, K_claim_factor=K_CLAIM_FACTOR
        )

        # Full-information: known V at announcement
        V_true_k = path.V[ann_idx]
        zeta_fi[k] = full_info_hedge_ratio(
            t_ann, T_CLAIM, V_true_k, Y_prev_k, d_prev_k, cfg,
            n_xi=300, rng=rng_h, K_claim_factor=K_CLAIM_FACTOR
        )

        # Benchmark: no jump, use benchmark filtered mean
        bm_mean = bench_filt.mean_pre[k]
        bm_std  = np.sqrt(max(bench_filt.var_pre[k], 1.0))
        V_bm_p  = np.maximum(
            np.random.default_rng(seed + k * 777).normal(bm_mean, bm_std, N_approx),
            cfg.epsilon_floor
        )
        # Benchmark hedge: no jump amplification, so A=1 and G=0 effectively
        # We compute the hedge ratio with beta=0 to disable jump amplification
        cfg_bm = ModelConfig(beta=0.0, seed=cfg.seed)
        zeta_bm[k], _, _ = gkw_hedge_ratio(
            t_ann, T_CLAIM, V_bm_p, w_particles,
            Y_prev_k, d_prev_k, cfg_bm,
            n_xi=300, rng=rng_h, K_claim_factor=K_CLAIM_FACTOR
        )

        print(f"  T_n={t_ann:.2f}: ζ_II={zeta_ii[k]:.4f}, ζ_FI={zeta_fi[k]:.4f}, "
              f"ζ_BM={zeta_bm[k]:.4f}")

    # ---- Residual hedging error proxy ----
    # Approximate as the claim value change minus hedge * equity change at each announcement
    residuals = []
    for k, t_ann in enumerate(ann_within):
        ann_idx = int(np.argmin(np.abs(path.times - t_ann)))
        V_pre = ext_filt.mean_pre[k]
        V_post = ext_filt.mean_post[k]
        T_rem_pre = T_CLAIM - t_ann
        T_rem_post = max(T_rem_pre - 1e-6, 0.0)

        from src.equity import bs_call
        from src.hedging import claim_value as cv_fn, equity_value as ev_fn
        V_pre_arr = np.array([V_pre])
        V_post_arr = np.array([V_post])

        dH = cv_fn(V_post_arr, t_ann, T_CLAIM, cfg, K_CLAIM_FACTOR)[0] - \
             cv_fn(V_pre_arr, t_ann, T_CLAIM, cfg, K_CLAIM_FACTOR)[0]
        dS = ev_fn(V_post_arr, t_ann, T_CLAIM, cfg)[0] - \
             ev_fn(V_pre_arr, t_ann, T_CLAIM, cfg)[0]
        residuals.append(dH - zeta_ii[k] * dS)

    metrics = {
        "mean_abs_zeta_II": float(np.mean(np.abs(zeta_ii))),
        "mean_abs_zeta_FI": float(np.mean(np.abs(zeta_fi))),
        "mean_abs_zeta_BM": float(np.mean(np.abs(zeta_bm))),
        "mean_abs_residual": float(np.mean(np.abs(residuals))),
        "max_abs_residual": float(np.max(np.abs(residuals))),
    }

    # ---- Save ----
    df = pd.DataFrame({
        "ann_time": ann_within,
        "zeta_II": zeta_ii,
        "zeta_FI": zeta_fi,
        "zeta_BM": zeta_bm,
        "residual": residuals,
    })
    csv_path = os.path.join(RESULTS_DIR, "exp6_hedging.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Exp 6] Saved data to {csv_path}")

    _plot_exp6(ann_within, zeta_ii, zeta_fi, zeta_bm, residuals)

    return {"metrics": metrics, "df": df}


def _plot_exp6(ann_times, zeta_ii, zeta_fi, zeta_bm, residuals):
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))

    ax = axes[0]
    ax.plot(ann_times, zeta_ii, "r-o", lw=1.5, ms=6, label="Incomplete-info ($\\zeta^{II}$)")
    ax.plot(ann_times, zeta_fi, "b-s", lw=1.5, ms=6, label="Full-info ($\\zeta^{FI}$)")
    ax.plot(ann_times, zeta_bm, "g-^", lw=1.5, ms=6, label="Benchmark ($\\zeta^{BM}$)")
    for t in ann_times:
        ax.axvline(t, color="gray", lw=0.5, alpha=0.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Hedge Ratio $\\zeta$")
    ax.set_title("Exp 6: GKW Local Risk-Minimizing Hedge Ratios")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.bar(ann_times, residuals, width=0.04, color="purple", alpha=0.7, label="Residual $\\Delta H - \\zeta \\Delta S$")
    ax.axhline(0, color="black", lw=0.8)
    for t in ann_times:
        ax.axvline(t, color="gray", lw=0.5, alpha=0.5)
    ax.set_xlabel("Announcement Time (years)")
    ax.set_ylabel("Hedging Residual")
    ax.set_title("Orthogonal Residual at Disclosure Dates")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp6_hedging.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Exp 6] Saved figure to {fig_path}")


if __name__ == "__main__":
    result = run_exp6()
    print("\n=== Exp 6 Metrics ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v:.4f}")
