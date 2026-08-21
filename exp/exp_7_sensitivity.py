"""
Experiment 7 – Sensitivity Analysis: Amplification, Observation Noise, Disclosure Frequency

Reproduces Table 2 sensitivity analysis:
  Panel A: beta in {0, 0.25, 0.5, 0.75, 1.0}
  Panel B: sigma_eta in {0.05, 0.10, 0.15, 0.20, 0.25}  [common random numbers, 5000 paths]
  Panel C: announcement frequency in {quarterly=4, monthly=12, weekly=52}
  Panel D: best/base/worst combined cases

Outputs: 1Y spread (bps), 1Y default probability (%), RMSE at t=1, equity value, jump-risk share (%).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from config import ModelConfig, BASELINE
from src.model import simulate_path
from src.filters import run_particle_filter


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

N_BATCHES = 20
N_PATHS_PANEL_B = 5_000      # Panel B with common random numbers
N_PATHS_DEFAULT = 2_000      # Panels A, C, D


def _run_scenario_metrics(
    cfg: ModelConfig,
    n_paths: int,
    seed: int,
    run_filter: bool = True,
) -> dict:
    """
    Simulate n_paths paths under cfg and compute all required metrics.

    Returns
    -------
    dict with lists (one entry per path) for aggregation.
    """
    rng = np.random.default_rng(seed)
    dt = cfg.dt
    T_eval = 1.0
    n_steps_eval = int(round(T_eval / dt))

    defaults_1yr = []
    jump_defaults = []
    V_true_1yr = []
    hat_V_1yr = []
    S_hat_1yr = []

    for m in range(n_paths):
        path = simulate_path(cfg, rng)

        # ---- Default metrics ----
        defaulted = float(path.tau <= T_eval)
        defaults_1yr.append(defaulted)
        jump_defaults.append(float(path.tau <= T_eval and path.tau_is_jump))

        # ---- Latent value at t=1 ----
        idx = min(n_steps_eval, len(path.V) - 1)
        V_true = path.V[idx] if not path.defaulted[idx] else 0.0
        V_true_1yr.append(V_true)

        # ---- Filter ----
        if run_filter and not all(path.defaulted[:n_steps_eval + 1]):
            ann_times = path.ann_times
            dividends = path.dividends
            dY_obs = path.dY
            Y_cum = cfg.Y_0
            Y_obs = []
            for dy in dY_obs:
                Y_cum += dy
                Y_obs.append(Y_cum)

            rng_f = np.random.default_rng(seed + m * 13 + 7)
            filt = run_particle_filter(
                ann_times, dividends, dY_obs, Y_obs, cfg,
                rng=rng_f, full_times=path.times,
            )
            hat_V = filt.mean[idx]

            # Equity via BS on filtered mean
            from src.equity import bs_call
            T_rem = 1.0   # 1-year equity evaluated at t=1 → 0 remaining; use 2yr maturity
            S = bs_call(hat_V, cfg.K_0, cfg.r, cfg.sigma_V, 1.0) if not path.defaulted[idx] else 0.0
        else:
            hat_V = 0.0
            S = 0.0

        hat_V_1yr.append(hat_V)
        S_hat_1yr.append(S)

    # ---- Aggregate ----
    p_default = float(np.mean(defaults_1yr))
    total_defaults = sum(defaults_1yr)
    jump_share = (float(np.sum(jump_defaults)) / total_defaults * 100.0) if total_defaults > 0 else 0.0

    p_surv = 1.0 - p_default
    spread_bps = ((-np.log(max(p_surv, 1e-12)) / 1.0) * 10_000.0) if p_surv > 0 else 999_999.0

    errors = np.array(hat_V_1yr) - np.array(V_true_1yr)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    equity_mean = float(np.mean(S_hat_1yr))

    return {
        "spread_bps": spread_bps,
        "default_prob_pct": p_default * 100.0,
        "rmse": rmse,
        "equity_mean": equity_mean,
        "jump_risk_share_pct": jump_share,
    }


def _batch_mean_se(metrics_list: list, key: str) -> tuple:
    """Compute batch-mean standard error across 20 batches."""
    vals = [m[key] for m in metrics_list]
    n = len(vals)
    batch_size = n // N_BATCHES
    batch_means = []
    for b in range(N_BATCHES):
        batch = vals[b * batch_size: (b + 1) * batch_size]
        batch_means.append(np.mean(batch))
    return float(np.mean(batch_means)), float(np.std(batch_means) / np.sqrt(N_BATCHES))


def run_panel(
    varied_param: str,
    values: list,
    base_cfg: ModelConfig,
    n_paths: int,
    seed: int,
    panel_label: str,
) -> pd.DataFrame:
    """Run one panel of the sensitivity table."""
    rows = []
    for val in values:
        kwargs = {varied_param: val}
        cfg_scenario = ModelConfig(**{**base_cfg.__dict__, **kwargs})
        print(f"  [{panel_label}] {varied_param}={val} ...")
        metrics = _run_scenario_metrics(cfg_scenario, n_paths, seed)
        row = {varied_param: val, **metrics}
        rows.append(row)
        print(f"    spread={metrics['spread_bps']:.1f}bps, "
              f"default={metrics['default_prob_pct']:.1f}%, "
              f"RMSE={metrics['rmse']:.3f}, "
              f"equity={metrics['equity_mean']:.3f}, "
              f"jump_share={metrics['jump_risk_share_pct']:.1f}%")

    return pd.DataFrame(rows)


def run_exp7(
    cfg: ModelConfig = BASELINE,
    n_paths_ab: int = 2_000,
    n_paths_cd: int = 2_000,
    seed: int = 42,
) -> dict:
    """
    Run experiment 7: sensitivity analysis across all panels.

    Parameters
    ----------
    cfg : ModelConfig
    n_paths_ab : int
        Paths for Panels A, B.
    n_paths_cd : int
        Paths for Panels C, D.
    seed : int

    Returns
    -------
    dict with DataFrames for each panel.
    """
    results = {}

    # ---- Panel A: vary beta ----
    print("\n[Exp 7] Panel A: Amplification (beta) ...")
    df_A = run_panel("beta", [0.0, 0.25, 0.5, 0.75, 1.0], cfg, n_paths_ab, seed, "A")
    results["panel_A"] = df_A

    # ---- Panel B: vary sigma_eta ----
    print("\n[Exp 7] Panel B: Observation noise (sigma_eta) ...")
    df_B = run_panel("sigma_eta", [0.05, 0.10, 0.15, 0.20, 0.25], cfg, n_paths_ab, seed, "B")
    results["panel_B"] = df_B

    # ---- Panel C: vary announcement frequency ----
    print("\n[Exp 7] Panel C: Announcement frequency ...")
    freq_values = [4, 12, 52]
    freq_labels = ["quarterly", "monthly", "weekly"]
    rows_C = []
    for freq, label in zip(freq_values, freq_labels):
        cfg_c = ModelConfig(**{**cfg.__dict__, "freq": freq})
        print(f"  [C] freq={freq}/yr ({label}) ...")
        metrics = _run_scenario_metrics(cfg_c, n_paths_cd, seed)
        row = {"freq_per_yr": freq, "freq_label": label, **metrics}
        rows_C.append(row)
        print(f"    spread={metrics['spread_bps']:.1f}bps, "
              f"default={metrics['default_prob_pct']:.1f}%, "
              f"RMSE={metrics['rmse']:.3f}, "
              f"jump_share={metrics['jump_risk_share_pct']:.1f}%")
    df_C = pd.DataFrame(rows_C)
    results["panel_C"] = df_C

    # ---- Panel D: combined best/base/worst ----
    print("\n[Exp 7] Panel D: Combined cases ...")
    cases = [
        ("best",  {"beta": 0.0,  "sigma_eta": 0.05, "freq": 4}),
        ("base",  {"beta": 0.5,  "sigma_eta": 0.10, "freq": 4}),
        ("worst", {"beta": 1.0,  "sigma_eta": 0.25, "freq": 52}),
    ]
    rows_D = []
    for case_name, params in cases:
        cfg_d = ModelConfig(**{**cfg.__dict__, **params})
        print(f"  [D] {case_name}: {params} ...")
        metrics = _run_scenario_metrics(cfg_d, n_paths_cd, seed)
        row = {"case": case_name, **params, **metrics}
        rows_D.append(row)
        print(f"    spread={metrics['spread_bps']:.1f}bps, "
              f"default={metrics['default_prob_pct']:.1f}%, "
              f"RMSE={metrics['rmse']:.3f}, "
              f"jump_share={metrics['jump_risk_share_pct']:.1f}%")
    df_D = pd.DataFrame(rows_D)
    results["panel_D"] = df_D

    # ---- Save all panels ----
    for name, df in results.items():
        csv_path = os.path.join(RESULTS_DIR, f"exp7_{name}.csv")
        df.to_csv(csv_path, index=False)
        print(f"[Exp 7] Saved {name} to {csv_path}")

    _plot_exp7(results)

    return results


def _plot_exp7(results):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel A: beta vs spread and RMSE
    ax = axes[0, 0]
    df = results["panel_A"]
    ax2 = ax.twinx()
    ax.plot(df["beta"], df["spread_bps"], "b-o", lw=1.5, label="Spread (bps)")
    ax2.plot(df["beta"], df["rmse"], "r-s", lw=1.5, label="RMSE")
    ax.set_xlabel("β (amplification)")
    ax.set_ylabel("1Y Spread (bps)", color="blue")
    ax2.set_ylabel("Filter RMSE", color="red")
    ax.set_title("Panel A: Amplification (β)")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: sigma_eta vs RMSE
    ax = axes[0, 1]
    df = results["panel_B"]
    ax.plot(df["sigma_eta"], df["rmse"], "r-o", lw=1.5, label="RMSE")
    ax.plot(df["sigma_eta"], df["spread_bps"] / 100, "b--s", lw=1.2,
            label="Spread/100 (bps)")
    ax.set_xlabel("σ_η (observation noise)")
    ax.set_ylabel("Value")
    ax.set_title("Panel B: Observation Noise")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: frequency vs jump-risk share and default prob
    ax = axes[1, 0]
    df = results["panel_C"]
    x = np.arange(len(df))
    ax.bar(x - 0.15, df["default_prob_pct"], 0.3, label="Default %", color="blue", alpha=0.7)
    ax.bar(x + 0.15, df["jump_risk_share_pct"], 0.3, label="Jump-risk %", color="red", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(df["freq_label"])
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Panel C: Disclosure Frequency")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: best/base/worst comparison
    ax = axes[1, 1]
    df = results["panel_D"]
    x = np.arange(len(df))
    metrics_to_show = ["spread_bps", "rmse", "equity_mean", "jump_risk_share_pct"]
    colors = ["blue", "red", "green", "orange"]
    for i, (m, c) in enumerate(zip(metrics_to_show, colors)):
        vals = df[m].values
        # Normalise to [0,1] for multi-metric plot
        v_min, v_max = vals.min(), vals.max()
        v_norm = (vals - v_min) / (v_max - v_min + 1e-12)
        ax.plot(x, v_norm, f"-o", color=c, lw=1.5, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(df["case"])
    ax.set_ylabel("Normalised value")
    ax.set_title("Panel D: Best / Base / Worst")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    plt.suptitle("Exp 7: Sensitivity Analysis – Table 2 Reproduction", fontsize=13)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp7_sensitivity.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Exp 7] Saved figure to {fig_path}")


if __name__ == "__main__":
    result = run_exp7(n_paths_ab=500, n_paths_cd=500)   # reduced for quick run
    print("\n=== Exp 7 Panel A ===")
    print(result["panel_A"].to_string(index=False))
    print("\n=== Exp 7 Panel B ===")
    print(result["panel_B"].to_string(index=False))
    print("\n=== Exp 7 Panel C ===")
    print(result["panel_C"].to_string(index=False))
    print("\n=== Exp 7 Panel D ===")
    print(result["panel_D"].to_string(index=False))
