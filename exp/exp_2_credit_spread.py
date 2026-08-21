"""
Experiment 2 – Credit Spread Term Structure Under Predictable Disclosure Risk

Reproduces the term-structure experiment comparing:
(a) Diffusion-only benchmark
(b) Extended model – neutral sentiment
(c) Extended model – negative sentiment

Uses 50,000 Monte Carlo paths to estimate survival probabilities and converts
them to zero-recovery credit spreads in basis points.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import ModelConfig, BASELINE
from src.credit_spread import term_structure


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp2(cfg: ModelConfig = BASELINE, n_paths: int = 50_000, seed: int = 42) -> dict:
    """
    Run experiment 2: credit spread term structure.

    Parameters
    ----------
    cfg : ModelConfig
    n_paths : int
        Number of Monte Carlo paths per scenario.
    seed : int

    Returns
    -------
    dict with keys: maturities, spreads_bench, spreads_neutral, spreads_negative
    """
    # Dense maturity grid to reveal sawtooth
    mats = np.round(np.arange(0.25, 5.25, 0.25), 10)

    print(f"[Exp 2] Simulating {n_paths:,} paths per scenario ...")

    # (a) Benchmark diffusion-only
    print("  (a) Benchmark ...")
    rng_a = np.random.default_rng(seed)
    mats, surv_bench, spread_bench = term_structure(
        cfg=cfg, n_paths=n_paths, maturities=mats,
        use_extended=False, forced_negative=False, rng=rng_a
    )

    # (b) Extended – neutral sentiment
    print("  (b) Extended neutral ...")
    rng_b = np.random.default_rng(seed)   # same seed for CRN
    _, surv_neutral, spread_neutral = term_structure(
        cfg=cfg, n_paths=n_paths, maturities=mats,
        use_extended=True, forced_negative=False, rng=rng_b
    )

    # (c) Extended – negative sentiment (forced)
    print("  (c) Extended negative ...")
    rng_c = np.random.default_rng(seed)
    _, surv_neg, spread_neg = term_structure(
        cfg=cfg, n_paths=n_paths, maturities=mats,
        use_extended=True, forced_negative=True, rng=rng_c
    )

    metrics = {
        "benchmark_5yr_spread_bps": float(spread_bench[-1]),
        "neutral_5yr_spread_bps": float(spread_neutral[-1]),
        "negative_5yr_spread_bps": float(spread_neg[-1]),
        "benchmark_1yr_spread_bps": float(spread_bench[mats == 1.0][0]) if 1.0 in mats else np.nan,
        "neutral_1yr_spread_bps": float(spread_neutral[mats == 1.0][0]) if 1.0 in mats else np.nan,
        "negative_1yr_spread_bps": float(spread_neg[mats == 1.0][0]) if 1.0 in mats else np.nan,
    }

    # ------------------------------------------------------------------ save
    df = pd.DataFrame({
        "maturity": mats,
        "surv_bench": surv_bench,
        "surv_neutral": surv_neutral,
        "surv_negative": surv_neg,
        "spread_bench_bps": spread_bench,
        "spread_neutral_bps": spread_neutral,
        "spread_negative_bps": spread_neg,
    })
    csv_path = os.path.join(RESULTS_DIR, "exp2_credit_spread.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Exp 2] Saved data to {csv_path}")

    _plot_exp2(mats, spread_bench, spread_neutral, spread_neg)

    return {
        "maturities": mats,
        "spreads_bench": spread_bench,
        "spreads_neutral": spread_neutral,
        "spreads_negative": spread_neg,
        "metrics": metrics,
    }


def _plot_exp2(mats, spread_bench, spread_neutral, spread_neg):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Full term structure
    ax = axes[0]
    ax.plot(mats, spread_bench, "b-o", ms=4, lw=1.5, label="Diffusion benchmark")
    ax.plot(mats, spread_neutral, "g-s", ms=4, lw=1.5, label="Extended (neutral)")
    ax.plot(mats, spread_neg, "r-^", ms=4, lw=1.5, label="Extended (negative sentiment)")
    for t in np.arange(0.25, 5.25, 0.25):
        ax.axvline(t, color="gray", lw=0.3, alpha=0.5)
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Credit Spread (bps)")
    ax.set_title("Exp 2: Credit Spread Term Structure")
    ax.legend()
    ax.grid(alpha=0.3)

    # Short-end zoom (sawtooth)
    ax = axes[1]
    short_mask = mats <= 2.25
    ax.plot(mats[short_mask], spread_bench[short_mask], "b-o", ms=5, lw=1.5,
            label="Diffusion benchmark")
    ax.plot(mats[short_mask], spread_neutral[short_mask], "g-s", ms=5, lw=1.5,
            label="Extended (neutral)")
    ax.plot(mats[short_mask], spread_neg[short_mask], "r-^", ms=5, lw=1.5,
            label="Extended (negative)")
    for t in np.arange(0.25, 2.5, 0.25):
        ax.axvline(t, color="gray", lw=0.5, alpha=0.7, ls="--")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Credit Spread (bps)")
    ax.set_title("Short-End: Sawtooth Pattern")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "exp2_credit_spread_term_structure.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Exp 2] Saved figure to {fig_path}")


if __name__ == "__main__":
    result = run_exp2(n_paths=10_000)   # reduced for quick run; use 50k for production
    print("\n=== Exp 2 Metrics ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v:.2f}")
