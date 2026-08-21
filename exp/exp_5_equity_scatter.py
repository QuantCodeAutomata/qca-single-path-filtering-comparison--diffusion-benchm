"""
Experiment 5 – Equity vs Asset-Value Scatter Under Incomplete Information

Cross-sectional scatter of S_1^H vs V_1 at t=1 year for:
(a) Diffusion-only benchmark
(b) Extended model – neutral sentiment
(c) Extended model – negative sentiment

Uses 1,000 paths per scenario evaluated at t=1 year.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from config import ModelConfig, BASELINE
from src.model import simulate_path, simulate_benchmark_path
from src.filters import run_benchmark_filter, run_particle_filter
from src.equity import equity_path_approximation


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

EVAL_T = 1.0


def _eval_equity_at_t(path, filt, t_eval, cfg, T_maturity=2.0):
    """Return (V_true, S_H) at the specified time from a path+filter."""
    idx = int(np.argmin(np.abs(filt.times - t_eval)))

    if path.defaulted[min(idx, len(path.defaulted) - 1)]:
        return 0.0, 0.0

    V_true = path.V[idx]
    # Use filtered mean as the single representative state
    V_hat = filt.mean[idx]
    T_rem = T_maturity - t_eval
    from src.equity import bs_call
    S_H = bs_call(V_hat, cfg.K_0, cfg.r, cfg.sigma_V, T_rem)
    return float(V_true), float(S_H)


def run_scenario(cfg, n_paths, seed, use_extended, forced_negative=False, T_maturity=2.0):
    """Run n_paths through the model and filter, return (V1, S1H) arrays."""
    rng = np.random.default_rng(seed)
    V1_list, S1H_list = [], []

    for m in range(n_paths):
        if (m + 1) % 200 == 0:
            print(f"    Path {m+1}/{n_paths}")

        if use_extended:
            path = simulate_path(cfg, rng)
        else:
            path = simulate_benchmark_path(cfg, rng)

        ann_times = path.ann_times
        dividends = path.dividends
        dY_obs = path.dY
        Y_cum = cfg.Y_0
        Y_obs = []
        for dy in dY_obs:
            Y_cum += dy
            Y_obs.append(Y_cum)

        rng_f = np.random.default_rng(seed + m * 7 + 3)
        if use_extended:
            filt = run_particle_filter(
                ann_times, dividends, dY_obs, Y_obs, cfg,
                rng=rng_f, full_times=path.times,
                forced_sentiment_negative=forced_negative,
            )
        else:
            filt = run_benchmark_filter(
                ann_times, dividends, dY_obs, Y_obs, cfg,
                full_times=path.times,
            )

        V1, S1 = _eval_equity_at_t(path, filt, EVAL_T, cfg, T_maturity=T_maturity)
        V1_list.append(V1)
        S1H_list.append(S1)

    return np.array(V1_list), np.array(S1H_list)


def run_exp5(
    cfg: ModelConfig = BASELINE,
    n_paths: int = 1_000,
    seed: int = 42,
) -> dict:
    """
    Run experiment 5: equity vs asset-value scatter.

    Parameters
    ----------
    cfg : ModelConfig
    n_paths : int
    seed : int

    Returns
    -------
    dict with arrays and metrics.
    """
    print(f"[Exp 5] Running {n_paths} paths per scenario at t={EVAL_T}yr ...")

    print("  (a) Benchmark ...")
    V1_bench, S1_bench = run_scenario(cfg, n_paths, seed, use_extended=False)

    print("  (b) Extended neutral ...")
    V1_neutral, S1_neutral = run_scenario(cfg, n_paths, seed, use_extended=True, forced_negative=False)

    print("  (c) Extended negative ...")
    V1_neg, S1_neg = run_scenario(cfg, n_paths, seed, use_extended=True, forced_negative=True)

    # ---- Metrics ----
    def corr_and_iqr(V, S):
        mask = (V > 0) & (S >= 0)
        corr = float(pearsonr(V[mask], S[mask])[0]) if mask.sum() > 5 else np.nan
        iqr = float(np.percentile(S[mask], 75) - np.percentile(S[mask], 25)) if mask.sum() > 5 else np.nan
        return corr, iqr

    corr_b, iqr_b = corr_and_iqr(V1_bench, S1_bench)
    corr_n, iqr_n = corr_and_iqr(V1_neutral, S1_neutral)
    corr_neg, iqr_neg = corr_and_iqr(V1_neg, S1_neg)

    metrics = {
        "bench_corr_V1_S1H": corr_b,
        "neutral_corr_V1_S1H": corr_n,
        "negative_corr_V1_S1H": corr_neg,
        "bench_iqr_S1H": iqr_b,
        "neutral_iqr_S1H": iqr_n,
        "negative_iqr_S1H": iqr_neg,
        "bench_mean_S1H": float(np.mean(S1_bench[S1_bench >= 0])),
        "neutral_mean_S1H": float(np.mean(S1_neutral[S1_neutral >= 0])),
        "negative_mean_S1H": float(np.mean(S1_neg[S1_neg >= 0])),
    }

    # ---- Save ----
    df = pd.DataFrame({
        "V1_bench": V1_bench, "S1H_bench": S1_bench,
        "V1_neutral": V1_neutral, "S1H_neutral": S1_neutral,
        "V1_negative": V1_neg, "S1H_negative": S1_neg,
    })
    csv_path = os.path.join(RESULTS_DIR, "exp5_equity_scatter.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Exp 5] Saved data to {csv_path}")

    _plot_exp5(V1_bench, S1_bench, V1_neutral, S1_neutral, V1_neg, S1_neg, metrics)

    return {"metrics": metrics, "df": df}


def _plot_exp5(V1_b, S1_b, V1_n, S1_n, V1_neg, S1_neg, metrics):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

    datasets = [
        (V1_b, S1_b, "blue", "Benchmark"),
        (V1_n, S1_n, "green", "Extended (neutral)"),
        (V1_neg, S1_neg, "red", "Extended (negative)"),
    ]
    corr_vals = [
        metrics["bench_corr_V1_S1H"],
        metrics["neutral_corr_V1_S1H"],
        metrics["negative_corr_V1_S1H"],
    ]

    for ax, (V1, S1, color, label), corr in zip(axes, datasets, corr_vals):
        mask = (V1 > 0) & (S1 >= 0)
        ax.scatter(V1[mask], S1[mask], color=color, alpha=0.25, s=10, label=label)

        # Binned conditional mean (skip when too few surviving paths)
        if mask.sum() < 10:
            ax.set_title(f"{label}\nCorr={corr:.3f} (insufficient data)")
            ax.grid(alpha=0.3)
            continue
        bins = np.percentile(V1[mask], np.linspace(5, 95, 15))
        bin_means_V, bin_means_S = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            in_bin = mask & (V1 >= lo) & (V1 < hi)
            if in_bin.sum() > 5:
                bin_means_V.append(V1[in_bin].mean())
                bin_means_S.append(S1[in_bin].mean())
        if bin_means_V:
            ax.plot(bin_means_V, bin_means_S, "k-", lw=2, label="Bin mean")

        ax.set_xlabel("$V_1$ (Latent Asset Value)")
        ax.set_title(f"{label}\nCorr={corr:.3f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("$S_1^H$ (Partial-Info Equity)")
    plt.suptitle("Exp 5: Equity vs Asset-Value Scatter at t=1yr", fontsize=13)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp5_equity_scatter.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Exp 5] Saved figure to {fig_path}")


if __name__ == "__main__":
    result = run_exp5(n_paths=300)   # reduced for quick run; use 1000 for production
    print("\n=== Exp 5 Metrics ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v:.4f}")
