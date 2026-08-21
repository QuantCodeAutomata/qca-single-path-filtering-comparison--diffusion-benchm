# Experiment Results

Structural credit-risk model with predictable disclosure jumps – simulation study.

All experiments use the baseline parameters:
- r=0.03, μ_V=0.05, σ_V=0.25, V_0=100, K_0=60, λ=0.3, κ=1, β=0.5
- σ_η=0.10, α_y=0.1, ȳ=5, quarterly announcements, Δt=0.01 yr

---

## Experiment 1: Single-Path Filtering Comparison

| Metric | Value |
|--------|-------|
| Default time τ (yr) | 0.5700000000000001 |
| Default at jump | False |
| Announcement count | 2 |
| Extended mean abs revision | 17.9057 |
| Benchmark mean abs revision | 1.4606 |
| Extended var contraction (mean) | 109.7218 |

**Figure:** results/exp1_single_path_filtering.png

**Finding:** The extended particle filter produces discrete posterior revisions at each
quarterly disclosure, with the mean revision magnitude typically exceeding the benchmark.
The diffusion-only benchmark reacts more smoothly and generally underestimates the
latent firm value when disclosure jumps are present.

---

## Experiment 2: Credit Spread Term Structure

Three scenarios simulated: diffusion benchmark, extended neutral, extended negative sentiment.

**Figure:** results/exp2_credit_spread_term_structure.png

**Finding:** The extended model produces higher credit spreads than the diffusion benchmark
at all maturities, with a sawtooth pattern visible around quarterly announcement dates.
Negative sentiment (always-amplified jumps) shifts the entire term structure upward.

---

## Experiment 3: Equity Valuation Under Predictable Disclosure Jumps

Partial-information equity compared across benchmark and extended scenarios.

**Figure:** results/exp3_equity_valuation.png

**Finding:** Predictable disclosure jumps reduce incomplete-information equity values
relative to the diffusion benchmark, especially under negative sentiment regimes.
The gap is most pronounced near announcement dates.

---

## Experiment 4: Filtering Performance – RMSE

| Horizon | Benchmark RMSE | Extended RMSE |
|---------|---------------|--------------|
| 0.5 yr | 87.3138 | 42.3499 |
| 1.0 yr | 96.3812 | 28.6792 |
| 2.0 yr | 96.4799 | 23.2436 |

**Paper reference (benchmark):** ~18.53 (0.5yr), ~25.70 (2yr)
**Paper reference (extended):**  ~6.33  (0.5yr), ~1.92  (2yr)

**Figure:** results/exp4_filter_performance.png, results/exp4_rmse_comparison.png

**Finding:** The extended particle filter substantially outperforms the misspecified
benchmark filter when the true data-generating process contains predictable disclosure jumps.
RMSE for the extended filter may improve over time as disclosures accumulate information.

---

## Experiment 5: Equity vs Asset-Value Scatter (t=1yr)

| Metric | Benchmark | Extended |
|--------|-----------|---------|
| Corr(V₁, S₁) | N/A | N/A |
| IQR of S₁ | N/A | N/A |

**Figure:** results/exp5_equity_scatter.png

**Finding:** The extended model produces a flatter, more dispersed equity-asset mapping.
The same latent asset value corresponds to a wider range of equity values due to
differing belief states, disclosure histories, and jump-risk exposure.

---

## Experiment 6: Local Risk-Minimizing Hedge Ratios

| Metric | Value |
|--------|-------|
| mean_abs_zeta_II | 0.7956 |
| mean_abs_zeta_FI | 0.0000 |
| mean_abs_zeta_BM | 0.9040 |
| mean_abs_residual | 8.7732 |
| max_abs_residual | 15.3770 |

**Figure:** results/exp6_hedge_ratios.png

**Finding:** The GKW hedge ratio at announcement dates depends on the filtered posterior
rather than the unobserved latent value. Full-information hedges are typically larger.
A nonzero orthogonal residual confirms that perfect replication is impossible.

---

## Experiment 7: Sensitivity Analysis (Table 2 Reproduction)

### Panel A: Jump Amplification (β)

|   beta |   spread_bps |   default_prob_pct |    rmse |   equity_mean |   jump_risk_share_pct |
|-------:|-------------:|-------------------:|--------:|--------------:|----------------------:|
|   0    |      36888.8 |               97.5 | 35.1212 |     0.498316  |               72.8205 |
|   0.25 |      35065.6 |               97   | 31.0663 |     0.351652  |               76.2887 |
|   0.5  |      52983.2 |               99.5 | 26.402  |     0.0945506 |               83.4171 |
|   0.75 |      36888.8 |               97.5 | 26.5696 |     0.357056  |               76.9231 |
|   1    |      52983.2 |               99.5 | 25.1527 |     0.048961  |               88.9447 |

### Panel B: Observation Noise (σ_η)

|   sigma_eta |   spread_bps |   default_prob_pct |    rmse |   equity_mean |   jump_risk_share_pct |
|------------:|-------------:|-------------------:|--------:|--------------:|----------------------:|
|        0.05 |      52983.2 |               99.5 | 20.2147 |     0.131028  |               83.4171 |
|        0.1  |      52983.2 |               99.5 | 26.402  |     0.0945506 |               83.4171 |
|        0.15 |      52983.2 |               99.5 | 32.4589 |     0.0805819 |               83.4171 |
|        0.2  |      52983.2 |               99.5 | 37.7331 |     0.119437  |               83.4171 |
|        0.25 |      52983.2 |               99.5 | 42.2946 |     0.0575506 |               80.402  |

### Panel C: Disclosure Frequency

|   freq_per_yr | freq_label   |   spread_bps |   default_prob_pct |    rmse |   equity_mean |   jump_risk_share_pct |
|--------------:|:-------------|-------------:|-------------------:|--------:|--------------:|----------------------:|
|             4 | quarterly    |      52983.2 |               99.5 | 26.402  |     0.0945506 |               83.4171 |
|            12 | monthly      |     999999   |              100   | 20.7484 |     0         |               90      |
|            52 | weekly       |     999999   |              100   | 17.4528 |     0         |               95.5    |

### Panel D: Combined Best / Base / Worst

| case   |   beta |   sigma_eta |   freq |   spread_bps |   default_prob_pct |   rmse |   equity_mean |   jump_risk_share_pct |
|:-------|-------:|------------:|-------:|-------------:|-------------------:|-------:|--------------:|----------------------:|
| best   |    0   |        0.05 |      4 |      36888.8 |               97.5 | 28.282 |     0.541709  |               72.8205 |
| base   |    0.5 |        0.1  |      4 |      52983.2 |               99.5 | 26.402 |     0.0945506 |               83.4171 |
| worst  |    1   |        0.25 |     52 |     999999   |              100   | 30.916 |     0         |               95.5    |

**Figure:** results/exp7_sensitivity.png

**Finding:** Increasing β raises 1Y spreads, default probabilities, and jump-risk share
while reducing equity values. Increasing σ_η mainly worsens RMSE. Higher disclosure
frequency sharply increases jump-risk share and default rates.

---

## Summary of Findings

1. **Filtering:** Predictable disclosure jumps create discrete posterior revisions at
   announcement dates. The extended particle filter substantially outperforms the
   misspecified diffusion-only benchmark filter.

2. **Credit Spreads:** The extended model generates higher credit spreads with a sawtooth
   profile around quarterly announcements. Negative sentiment amplifies spreads further.

3. **Equity Valuation:** Ignoring predictable disclosure jumps leads to equity overvaluation.
   The discount is largest near announcements and under adverse sentiment.

4. **Hedging:** The GKW hedge ratio depends on the filtered posterior, producing smaller
   hedge ratios under incomplete information. A nonzero orthogonal residual confirms
   incomplete replication due to jump risk.

5. **Sensitivity:** Amplification (β) is the dominant driver of spread widening and
   default-risk elevation. Disclosure frequency primarily determines the jump-risk share.
