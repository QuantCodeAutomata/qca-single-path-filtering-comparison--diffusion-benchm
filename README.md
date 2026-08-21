# Structural Credit-Risk Model with Predictable Disclosure Jumps

Reproduces the single-path filtering comparison and six companion experiments from the
paper on incomplete-information structural credit risk under predictable disclosure risk.

---

## Model Overview

Firm value `V_t` follows a geometric Brownian motion between scheduled announcement
dates `T_n = n / freq`.  At each announcement:

- **Dividend:** `d_n = λ d_{n-1} + (1−λ) δ_n V_{T_n⁻}`, `δ_n ~ Beta(1, 20)`
- **Amplification:** `A_n = 1 + β · 1{Y_{T_{n-1}} < ȳ}`
- **Jump:** `G_n = −ξ_n V_{T_n⁻} A_n`, `ξ_n ~ Beta(2, 8)`
- **Update:** `V_{T_n} = V_{T_n⁻} + G_n − κ d_n`
- **Signal:** `ΔY_{T_n} = ln V_{T_n} + α_y Y_{T_{n-1}} + η_n`, `η_n ~ N(0, σ_η²)`

Default occurs when `V_t ≤ K_t`.  Under baseline calibration `κ = 1` so `K_t = 60` throughout.

### Baseline Parameters

| Parameter | Value |
|-----------|-------|
| r         | 0.03  |
| μ_V       | 0.05  |
| σ_V       | 0.25  |
| V_0       | 100   |
| K_0       | 60    |
| λ         | 0.3   |
| κ         | 1     |
| β         | 0.5   |
| ȳ         | 5     |
| α_y       | 0.1   |
| σ_η       | 0.10  |
| Δt        | 0.01  |
| freq      | 4 /yr |

---

## Repository Structure

```
├── config.py                  # ModelConfig dataclass + BASELINE singleton
├── run_all.py                 # Master runner for all 7 experiments
│
├── src/
│   ├── model.py               # simulate_path: latent path + announcements
│   ├── filters.py             # Algorithm 1 (benchmark grid) + Algorithm 2 (particle)
│   ├── likelihoods.py         # Dividend and observation kernels
│   ├── equity.py              # Black-Scholes approximation for equity values
│   ├── credit_spread.py       # Monte Carlo survival & credit-spread estimation
│   └── hedging.py             # GKW hedge ratio under incomplete information
│
├── exp/
│   ├── exp_1_single_path.py   # Single-path filtering comparison (Fig 1)
│   ├── exp_2_credit_spread.py # Credit spread term structure (Fig 2)
│   ├── exp_3_equity_valuation.py  # Equity valuation (Fig 3)
│   ├── exp_4_filter_performance.py # RMSE across 1,000 paths (Fig 4)
│   ├── exp_5_equity_scatter.py # Equity–asset scatter at t=1 yr (Fig 5)
│   ├── exp_6_hedging.py       # Local risk-minimizing hedge ratios (Fig 6)
│   └── exp_7_sensitivity.py   # Sensitivity table (Table 2, Panels A–D)
│
├── tests/
│   └── test_model.py          # 69 pytest tests
│
├── data/                      # Reserved for external data (empty – all synthetic)
│
└── results/                   # Figures (.png) + tables (.csv) + RESULTS.md
```

---

## Installation

```bash
pip install numpy scipy pandas matplotlib seaborn numba
```

All other dependencies (`scipy`, `pandas`, etc.) are standard scientific-Python packages.

---

## Running Experiments

### All experiments (production mode)
```bash
python run_all.py
```

### Fast mode (reduced path counts for quick validation)
```bash
python run_all.py --fast
```

### Individual experiment
```bash
python exp/exp_1_single_path.py
python exp/exp_7_sensitivity.py --fast
```

---

## Running Tests

```bash
pytest tests/test_model.py -v
```

Expected: **69 tests pass**.

---

## Key Implementation Notes

### Grid-alignment fix (config.py `announcement_times`)
Non-quarterly frequencies (monthly = 12/yr, weekly = 52/yr) produce ideal announcement
times (e.g. `1/12 ≈ 0.01923`) that do not land on the `dt = 0.01` Euler grid.
The method snaps each time to the nearest grid index via:

```python
k = round(t_ideal / dt)
t_snapped = round(k * dt, 10)
```

This ensures every announcement fires exactly once during simulation and filtering.

### Algorithm 1 — Benchmark grid filter
- State grid on `[48, 200]` with `M = 400` points
- Trinomial transition approximation for diffusion propagation
- Exact Beta(1, 20) dividend likelihood
- Normal observation likelihood

### Algorithm 2 — Extended particle filter
- `N = 2000` particles (fast mode: 500)
- Log-Euler propagation between announcements
- At announcements: draw `ξ_n`, apply jump, compute likelihoods
- Observation likelihood: `N(ΔY − (ln V + α_y Y_{prev}); 0, σ_η²)`
- Dividend pseudo-likelihood: `N(d − d̂; 0, (0.1 d̂)²)`
- Systematic resampling when `N_eff < N/3`

---

## Results Summary

See [`results/RESULTS.md`](results/RESULTS.md) for full tables and figures.

Key findings:
1. **Filtering:** Extended particle filter outperforms the benchmark by a wide margin when
   the truth contains predictable disclosure jumps.
2. **Credit Spreads:** Sawtooth term structure with pre-announcement widening and
   post-announcement compression; negative sentiment shifts spreads upward.
3. **Equity:** Predictable disclosure jumps reduce incomplete-information equity values;
   discount is largest under adverse sentiment near announcement dates.
4. **Hedging:** GKW hedge depends on the filtered posterior; nonzero orthogonal residual
   confirms incomplete replication due to jump risk.
5. **Sensitivity:** Amplification `β` is the dominant driver of spread widening; disclosure
   frequency mainly determines jump-risk share.
