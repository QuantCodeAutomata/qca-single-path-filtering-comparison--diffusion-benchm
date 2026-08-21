"""
Experiment 3 – Equity Valuation Under Predictable Disclosure Jumps

Compares partial-information equity values across:
(a) Diffusion-only benchmark
(b) Extended model – neutral sentiment
(c) Extended model – negative sentiment

Uses Black-Scholes approximation integrated over the filtered distribution
to compute S_t^H along simulated 2-year paths.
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
from src.equity import equity_ts_from_filter, bs_call


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

T_MATURITY = 2.0   # equity maturity for valuation


def _build_observables(path, cfg):
    """Extract observation streams from a simulated path."""
    ann_times = path.ann_times
    dividends = path.dividends
    dY_obs = path.dY
    Y_cum = cfg.Y_0
    Y_obs = []
    for dy in dY_obs:
        Y_cum += dy
        Y_obs.append(Y_cum)
    return ann_times, dividends, dY_obs, Y_obs


def run_single_path_equity(cfg, seed, use_extended, forced_negative=False):
    """Simulate path, run filter, compute equity time series."""
    rng = np.random.default_rng(seed)

    if use_extended:
        path = simulate_path(cfg, rng)
    else:
        path = simulate_benchmark_path(cfg, rng)

    ann_times, dividends, dY_obs, Y_obs = _build_observables(path, cfg)

    rng_filt = np.random.default_rng(seed + 50)
    if use_extended:
        filt = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=rng_filt, full_times=path.times,
            forced_sentiment_negative=forced_negative,
        )
    else:
        filt = run_benchmark_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            full_times=path.times,
        )

    times, equity = equity_ts_from_filter(path, filt, T_maturity=T_MATURITY, cfg=cfg)
    return path, filt, times, equity


def run_exp3(cfg: ModelConfig = BASELINE, seed: int = 42) -> dict:
    """
    Run experiment 3: equity valuation comparison.

    Parameters
    ----------
    cfg : ModelConfig
    seed : int

    Returns
    -------
    dict with keys: results per scenario and metrics
    """
    print("[Exp 3] Running equity valuation experiment ...")

    # Use same seed and underlying Brownian paths for comparability
    print("  (a) Benchmark diffusion ...")
    path_bench, filt_bench, times_b, eq_bench = run_single_path_equity(
        cfg, seed, use_extended=False
    )

    print("  (b) Extended – neutral sentiment ...")
    path_neutral, filt_neutral, times_n, eq_neutral = run_single_path_equity(
        cfg, seed, use_extended=True, forced_negative=False
    )

    print("  (c) Extended – negative sentiment ...")
    path_neg, filt_neg, times_neg, eq_neg = run_single_path_equity(
        cfg, seed, use_extended=True, forced_negative=True
    )

    # Compute equity discount at 1-year and 2-year marks
    def equity_at(eq_arr, times, t_target):
        idx = np.argmin(np.abs(times - t_target))
        return float(eq_arr[idx])

    metrics = {
        "bench_equity_1yr": equity_at(eq_bench, times_b, 1.0),
        "neutral_equity_1yr": equity_at(eq_neutral, times_n, 1.0),
        "negative_equity_1yr": equity_at(eq_neg, times_neg, 1.0),
        "bench_equity_2yr": equity_at(eq_bench, times_b, 2.0),
        "neutral_equity_2yr": equity_at(eq_neutral, times_n, 2.0),
        "negative_equity_2yr": equity_at(eq_neg, times_neg, 2.0),
        "discount_neutral_1yr": equity_at(eq_bench, times_b, 1.0) - equity_at(eq_neutral, times_n, 1.0),
        "discount_negative_1yr": equity_at(eq_bench, times_b, 1.0) - equity_at(eq_neg, times_neg, 1.0),
    }

    # ------------------------------------------------------------------ save
    df = pd.DataFrame({
        "time": times_b,
        "V_bench": path_bench.V,
        "V_neutral": path_neutral.V,
        "V_negative": path_neg.V,
        "K": path_bench.K,
        "equity_bench": eq_bench,
        "equity_neutral": eq_neutral,
        "equity_negative": eq_neg,
        "filt_mean_bench": filt_bench.mean,
        "filt_mean_neutral": filt_neutral.mean,
        "filt_mean_negative": filt_neg.mean,
    })
    csv_path = os.path.join(RESULTS_DIR, "exp3_equity_valuation.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Exp 3] Saved data to {csv_path}")

    _plot_exp3(times_b, path_bench, path_neutral, path_neg,
               eq_bench, eq_neutral, eq_neg, cfg)

    return {"metrics": metrics, "df": df}


def _plot_exp3(times, path_bench, path_neutral, path_neg,
               eq_bench, eq_neutral, eq_neg, cfg):
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # Panel 1: Latent firm values
    ax = axes[0]
    ax.plot(times, path_bench.V, "b-", lw=1.5, label="$V_t$ (benchmark)")
    ax.plot(times, path_neutral.V, "g-", lw=1.5, label="$V_t$ (neutral)")
    ax.plot(times, path_neg.V, "r-", lw=1.5, label="$V_t$ (negative)")
    ax.axhline(cfg.K_0, color="gray", lw=1.5, ls="-.", label=f"Barrier K={cfg.K_0}")
    for t in np.arange(0.25, 2.25, 0.25):
        ax.axvline(t, color="green", lw=0.4, alpha=0.4)
    ax.set_ylabel("Firm Value $V_t$")
    ax.set_title("Exp 3: Equity Valuation Under Predictable Disclosure Jumps")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Panel 2: Equity values
    ax = axes[1]
    ax.plot(times, eq_bench, "b-", lw=1.5, label="$S_t^H$ (benchmark)")
    ax.plot(times, eq_neutral, "g-", lw=1.5, label="$S_t^H$ (neutral)")
    ax.plot(times, eq_neg, "r-", lw=1.5, label="$S_t^H$ (negative)")
    for t in np.arange(0.25, 2.25, 0.25):
        ax.axvline(t, color="green", lw=0.4, alpha=0.4)
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Partial-Info Equity Value $S_t^H$")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp3_equity_valuation.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Exp 3] Saved figure to {fig_path}")


if __name__ == "__main__":
    result = run_exp3()
    print("\n=== Exp 3 Metrics ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v:.4f}")
