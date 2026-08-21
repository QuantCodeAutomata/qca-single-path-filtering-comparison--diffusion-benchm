"""
Experiment 4 – Filtering Performance Evaluation: Error Distributions and RMSE

Runs 1,000 synthetic paths under the extended model, applies both filters,
and computes RMSE and error histograms at t=0.5, 1.0, 2.0 years.

Expected results (from paper):
    Benchmark RMSE: ~18.53 (t=0.5), ~25.70 (t=2.0)
    Extended RMSE:  ~6.33  (t=0.5), ~1.92  (t=2.0)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import ModelConfig, BASELINE
from src.model import simulate_path
from src.filters import run_benchmark_filter, run_particle_filter


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

EVAL_HORIZONS = [0.5, 1.0, 2.0]


def _time_index(times, t_target):
    """Return index into times array closest to t_target."""
    return int(np.argmin(np.abs(times - t_target)))


def run_exp4(
    cfg: ModelConfig = BASELINE,
    n_paths: int = 1_000,
    seed: int = 42,
) -> dict:
    """
    Run experiment 4: multi-path filtering performance evaluation.

    Parameters
    ----------
    cfg : ModelConfig
    n_paths : int
        Number of synthetic paths.
    seed : int

    Returns
    -------
    dict with RMSE table and error arrays.
    """
    rng = np.random.default_rng(seed)

    bench_errors = {t: [] for t in EVAL_HORIZONS}
    ext_errors   = {t: [] for t in EVAL_HORIZONS}

    print(f"[Exp 4] Running {n_paths} paths ...")

    for m in range(n_paths):
        if (m + 1) % 100 == 0:
            print(f"  Path {m+1}/{n_paths} ...")

        path = simulate_path(cfg, rng)
        ann_times = path.ann_times
        dividends = path.dividends
        dY_obs = path.dY
        Y_cum = cfg.Y_0
        Y_obs = []
        for dy in dY_obs:
            Y_cum += dy
            Y_obs.append(Y_cum)

        full_times = path.times

        # ---- Benchmark filter ----
        rng_bench = np.random.default_rng(seed + m * 100 + 1)
        bench_filt = run_benchmark_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg, full_times=full_times
        )

        # ---- Extended particle filter ----
        rng_ext = np.random.default_rng(seed + m * 100 + 2)
        ext_filt = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=rng_ext, full_times=full_times
        )

        for t_eval in EVAL_HORIZONS:
            idx = _time_index(full_times, t_eval)

            # True latent value (0 if defaulted)
            if path.defaulted[idx]:
                V_true = 0.0
            else:
                V_true = path.V[idx]

            bench_errors[t_eval].append(bench_filt.mean[idx] - V_true)
            ext_errors[t_eval].append(ext_filt.mean[idx] - V_true)

    # ---- RMSE table ----
    rmse_table = {}
    for t in EVAL_HORIZONS:
        e_b = np.array(bench_errors[t])
        e_e = np.array(ext_errors[t])
        rmse_table[t] = {
            "bench_rmse": float(np.sqrt(np.mean(e_b ** 2))),
            "bench_mean_err": float(np.mean(e_b)),
            "bench_std_err": float(np.std(e_b)),
            "ext_rmse": float(np.sqrt(np.mean(e_e ** 2))),
            "ext_mean_err": float(np.mean(e_e)),
            "ext_std_err": float(np.std(e_e)),
        }

    print("\n=== Exp 4 RMSE Table ===")
    print(f"{'Horizon':>8} | {'Bench RMSE':>12} | {'Ext RMSE':>12}")
    print("-" * 38)
    for t in EVAL_HORIZONS:
        row = rmse_table[t]
        print(f"{t:>8.1f} | {row['bench_rmse']:>12.4f} | {row['ext_rmse']:>12.4f}")

    # ---- Save CSV ----
    rows = []
    for t in EVAL_HORIZONS:
        row = rmse_table[t].copy()
        row["horizon"] = t
        rows.append(row)
    df_rmse = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "exp4_rmse_table.csv")
    df_rmse.to_csv(csv_path, index=False)
    print(f"[Exp 4] Saved RMSE table to {csv_path}")

    # ---- Error distributions CSV ----
    err_df = pd.DataFrame()
    for t in EVAL_HORIZONS:
        col_b = f"bench_err_{t:.1f}yr"
        col_e = f"ext_err_{t:.1f}yr"
        err_df[col_b] = bench_errors[t]
        err_df[col_e] = ext_errors[t]
    err_df.to_csv(os.path.join(RESULTS_DIR, "exp4_errors.csv"), index=False)

    _plot_exp4(bench_errors, ext_errors, rmse_table)

    return {"rmse_table": rmse_table, "bench_errors": bench_errors,
            "ext_errors": ext_errors}


def _plot_exp4(bench_errors, ext_errors, rmse_table):
    n_horizons = len(EVAL_HORIZONS)
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, n_horizons, figure=fig)

    for col, t in enumerate(EVAL_HORIZONS):
        e_b = np.array(bench_errors[t])
        e_e = np.array(ext_errors[t])
        row_info = rmse_table[t]

        # Row 0: Benchmark histogram
        ax = fig.add_subplot(gs[0, col])
        ax.hist(e_b, bins=40, color="blue", alpha=0.7, density=True)
        ax.axvline(0, color="black", lw=1)
        ax.set_title(f"Benchmark  t={t}yr\nRMSE={row_info['bench_rmse']:.2f}")
        ax.set_xlabel("Error")
        if col == 0:
            ax.set_ylabel("Density")

        # Row 1: Extended histogram
        ax = fig.add_subplot(gs[1, col])
        ax.hist(e_e, bins=40, color="red", alpha=0.7, density=True)
        ax.axvline(0, color="black", lw=1)
        ax.set_title(f"Extended  t={t}yr\nRMSE={row_info['ext_rmse']:.2f}")
        ax.set_xlabel("Error")
        if col == 0:
            ax.set_ylabel("Density")

    plt.suptitle("Exp 4: Filtering Error Distributions", fontsize=14, y=1.01)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp4_filter_performance.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Exp 4] Saved figure to {fig_path}")

    # RMSE vs horizon bar chart
    fig, ax = plt.subplots(figsize=(7, 5))
    horizons = EVAL_HORIZONS
    bench_rmse = [rmse_table[t]["bench_rmse"] for t in horizons]
    ext_rmse   = [rmse_table[t]["ext_rmse"]   for t in horizons]
    x = np.arange(len(horizons))
    ax.bar(x - 0.15, bench_rmse, 0.3, label="Benchmark", color="blue", alpha=0.7)
    ax.bar(x + 0.15, ext_rmse,   0.3, label="Extended",  color="red",  alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"t={t}yr" for t in horizons])
    ax.set_ylabel("RMSE")
    ax.set_title("Exp 4: RMSE Comparison by Horizon")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig_path2 = os.path.join(RESULTS_DIR, "exp4_rmse_comparison.png")
    plt.savefig(fig_path2, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    result = run_exp4(n_paths=200)   # reduced for quick run; use 1000 for production
    print("\n=== Exp 4 Complete ===")
