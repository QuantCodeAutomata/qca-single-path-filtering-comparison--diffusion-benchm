"""
Experiment 1 – Single-Path Filtering Comparison:
Diffusion Benchmark vs Predictable-Disclosure Jump Model

Reproduces the single-path filtering illustration:
- One 2-year synthetic path under the extended model
- Algorithm 1 (diffusion benchmark grid filter)
- Algorithm 2 (extended predictable-jump particle filter)
- Time-series figure with latent V_t, filtered means, ±2σ bands,
  barrier K_t, cumulative Y_t, and 1{Y_t < 5} indicator
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import ModelConfig, BASELINE
from src.model import simulate_path
from src.filters import run_benchmark_filter, run_particle_filter


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp1(cfg: ModelConfig = BASELINE, seed: int = 42) -> dict:
    """
    Run experiment 1: single-path filtering comparison.

    Parameters
    ----------
    cfg : ModelConfig
    seed : int
        Random seed.

    Returns
    -------
    dict with keys: path, bench_filter, ext_filter, metrics
    """
    cfg_local = ModelConfig(seed=seed)

    rng = np.random.default_rng(seed)
    print("[Exp 1] Simulating latent path ...")
    path = simulate_path(cfg_local, rng)

    print(f"  Path: V_0={path.V[0]:.2f}, tau={path.tau:.3f} yr, "
          f"n_announcements={len(path.ann_times)}")

    # Build observable streams
    ann_times = path.ann_times
    dividends = path.dividends
    dY_obs = path.dY
    Y_obs = [sum(path.dY[:k+1]) + cfg_local.Y_0 for k in range(len(path.dY))]

    full_times = path.times

    print("[Exp 1] Running benchmark grid filter (Algorithm 1) ...")
    rng_bench = np.random.default_rng(seed + 10)
    bench_filter = run_benchmark_filter(
        ann_times=ann_times,
        dividends=dividends,
        dY_obs=dY_obs,
        Y_obs=Y_obs,
        cfg=cfg_local,
        full_times=full_times,
    )

    print("[Exp 1] Running extended particle filter (Algorithm 2) ...")
    rng_pf = np.random.default_rng(seed + 20)
    ext_filter = run_particle_filter(
        ann_times=ann_times,
        dividends=dividends,
        dY_obs=dY_obs,
        Y_obs=Y_obs,
        cfg=cfg_local,
        rng=rng_pf,
        full_times=full_times,
    )

    # ------------------------------------------------------------------ metrics
    ann_set = set(ann_times)
    revisions_ext = ext_filter.mean_post - ext_filter.mean_pre
    revisions_bench = bench_filter.mean_post - bench_filter.mean_pre
    var_contractions_ext = ext_filter.var_pre - ext_filter.var_post

    metrics = {
        "tau": path.tau,
        "tau_is_jump": path.tau_is_jump,
        "n_announcements": len(ann_times),
        "ext_mean_revision_abs_mean": float(np.mean(np.abs(revisions_ext))),
        "bench_mean_revision_abs_mean": float(np.mean(np.abs(revisions_bench))),
        "ext_var_contraction_mean": float(np.mean(var_contractions_ext)),
    }

    # ------------------------------------------------------------------ figure
    _plot_exp1(path, bench_filter, ext_filter, cfg_local, metrics)

    # ------------------------------------------------------------------ CSV
    df = pd.DataFrame({
        "time": full_times,
        "V_true": path.V,
        "K": path.K,
        "Y": path.Y,
        "defaulted": path.defaulted.astype(int),
        "bench_mean": bench_filter.mean,
        "bench_std": bench_filter.std,
        "ext_mean": ext_filter.mean,
        "ext_std": ext_filter.std,
    })
    csv_path = os.path.join(RESULTS_DIR, "exp1_single_path.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Exp 1] Saved path data to {csv_path}")

    return {"path": path, "bench_filter": bench_filter,
            "ext_filter": ext_filter, "metrics": metrics}


def _plot_exp1(path, bench_filter, ext_filter, cfg, metrics):
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    times = path.times

    # ---- Panel 1: Asset values and filters ----
    ax = axes[0]
    ax.plot(times, path.V, "k-", lw=1.5, label="Latent $V_t$")
    ax.plot(times, bench_filter.mean, "b--", lw=1.2, label="Benchmark filter mean")
    ax.plot(times, ext_filter.mean, "r-", lw=1.2, label="Extended filter mean")
    ax.fill_between(
        times,
        ext_filter.mean - 2 * ext_filter.std,
        ext_filter.mean + 2 * ext_filter.std,
        alpha=0.2, color="red", label="Extended ±2σ"
    )
    ax.axhline(cfg.K_0, color="gray", lw=1.5, ls="-.", label=f"Barrier K={cfg.K_0}")

    # Mark announcements
    for t in path.ann_times:
        ax.axvline(t, color="green", lw=0.5, alpha=0.4)

    if path.tau < np.inf:
        ax.axvline(path.tau, color="black", lw=2, ls=":", label=f"Default τ={path.tau:.2f}")

    ax.set_ylabel("Firm Value")
    ax.set_title("Exp 1: Single-Path Filtering Comparison")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    # ---- Panel 2: Cumulative signal Y_t ----
    ax = axes[1]
    ax.plot(times, path.Y, "purple", lw=1.5, label="$Y_t$ (cumulative signal)")
    ax.axhline(cfg.y_bar, color="orange", lw=1.2, ls="--",
               label=f"$\\bar{{y}}={cfg.y_bar}$")
    ax.fill_between(times, 0, 1, where=(path.Y < cfg.y_bar),
                    transform=ax.get_xaxis_transform(),
                    alpha=0.15, color="orange",
                    label="$1\\{{Y_t < \\bar{{y}}\\}}$")
    for t in path.ann_times:
        ax.axvline(t, color="green", lw=0.5, alpha=0.4)
    ax.set_ylabel("Signal $Y_t$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- Panel 3: Posterior revisions at announcements ----
    ax = axes[2]
    ann_idx = np.arange(len(path.ann_times))
    width = 0.08
    ax.bar(np.array(path.ann_times) - width,
           ext_filter.mean_post - ext_filter.mean_pre,
           width=width * 1.8, color="red", alpha=0.7, label="Extended revision")
    ax.bar(np.array(path.ann_times) + width,
           bench_filter.mean_post - bench_filter.mean_pre,
           width=width * 1.8, color="blue", alpha=0.7, label="Benchmark revision")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Posterior Mean Revision")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp1_single_path_filtering.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Exp 1] Saved figure to {fig_path}")


if __name__ == "__main__":
    result = run_exp1()
    metrics = result["metrics"]
    print("\n=== Exp 1 Metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
