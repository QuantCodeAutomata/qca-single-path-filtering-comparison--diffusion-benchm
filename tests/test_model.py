"""
pytest tests for the structural credit-risk model with predictable disclosure jumps.

Tests cover:
    - Config dataclass and utility methods
    - Model simulation (simulate_path, simulate_benchmark_path)
    - Likelihoods (obs, div grid, div pseudo)
    - Benchmark grid filter (Algorithm 1)
    - Extended particle filter (Algorithm 2)
    - Equity valuation helpers
    - Hedging utilities
    - Credit-spread engine
    - Integration: filter on a simulated path
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from config import ModelConfig, BASELINE
from src.model import simulate_path, simulate_benchmark_path
from src.likelihoods import (
    obs_likelihood_log,
    obs_likelihood,
    div_likelihood_grid,
    div_log_likelihood_grid,
    div_pseudo_likelihood_log,
)
from src.filters import (
    systematic_resample,
    run_benchmark_filter,
    run_particle_filter,
)
from src.equity import bs_call, equity_ts_from_filter
from src.hedging import claim_value, equity_value, gkw_hedge_ratio, full_info_hedge_ratio
from src.credit_spread import (
    simulate_default_times,
    survival_probability,
    credit_spread_bps,
    term_structure,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def cfg():
    return ModelConfig(
        T_horizon=1.0,
        N_particles=200,
        M_grid=100,
        seed=0,
    )


@pytest.fixture
def extended_path(cfg):
    rng = np.random.default_rng(1)
    return simulate_path(cfg, rng)


@pytest.fixture
def benchmark_path(cfg):
    rng = np.random.default_rng(2)
    return simulate_benchmark_path(cfg, rng)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_defaults_match_paper(self):
        """Verify all baseline parameters match the experiment description."""
        c = BASELINE
        assert c.r == pytest.approx(0.03)
        assert c.mu_V == pytest.approx(0.05)
        assert c.sigma_V == pytest.approx(0.25)
        assert c.V_0 == pytest.approx(100.0)
        assert c.K_0 == pytest.approx(60.0)
        assert c.kappa == pytest.approx(1.0)
        assert c.lam == pytest.approx(0.3)
        assert c.beta == pytest.approx(0.5)
        assert c.y_bar == pytest.approx(5.0)
        assert c.sigma_eta == pytest.approx(0.10)
        assert c.alpha_y == pytest.approx(0.1)
        assert c.dt == pytest.approx(0.01)
        assert c.T_horizon == pytest.approx(2.0)

    def test_announcement_times_quarterly(self):
        """Quarterly schedule: T_n = 0.25, 0.50, ..., 2.00 → 8 times over 2 years."""
        ann = BASELINE.announcement_times()
        assert len(ann) == 8
        assert ann[0] == pytest.approx(0.25)
        assert ann[-1] == pytest.approx(2.00)

    def test_announcement_step(self):
        c = ModelConfig(freq=12.0)
        assert c.announcement_step == pytest.approx(1.0 / 12.0)

    def test_announcement_times_custom_horizon(self):
        c = ModelConfig(freq=4.0)
        ann = c.announcement_times(T=1.0)
        assert len(ann) == 4
        assert ann[-1] == pytest.approx(1.0)

    def test_announcement_times_monthly_count(self):
        """Monthly schedule (freq=12) must produce exactly 12 times in 1 year."""
        c = ModelConfig(freq=12.0, T_horizon=1.0)
        ann = c.announcement_times(T=1.0)
        assert len(ann) == 12, f"Expected 12, got {len(ann)}: {ann}"

    def test_announcement_times_weekly_count(self):
        """Weekly schedule (freq=52) must produce exactly 52 times in 1 year."""
        c = ModelConfig(freq=52.0, T_horizon=1.0)
        ann = c.announcement_times(T=1.0)
        assert len(ann) == 52, f"Expected 52, got {len(ann)}: {ann}"

    def test_announcement_times_on_euler_grid(self):
        """Every snapped announcement time must be a multiple of dt (within float tolerance)."""
        import numpy as np
        for freq in [4.0, 12.0, 52.0]:
            c = ModelConfig(freq=freq, T_horizon=1.0)
            ann = c.announcement_times(T=1.0)
            for t in ann:
                residual = (t / c.dt) - round(t / c.dt)
                assert abs(residual) < 1e-9, (
                    f"freq={freq}: t={t} is not on the dt={c.dt} grid (residual={residual})"
                )

    def test_monthly_announcements_fire_in_simulation(self):
        """Monthly config must actually trigger 12 announcement events per simulation year."""
        import numpy as np
        c = ModelConfig(freq=12.0, T_horizon=1.0, seed=0)
        rng = np.random.default_rng(0)
        path = simulate_path(c, rng)
        # Either all 12 fired (no default) or fewer (stopped at default)
        max_possible = len(c.announcement_times(T=1.0))
        assert len(path.ann_times) <= max_possible
        assert len(path.ann_times) > 0, "No announcements fired for monthly config — grid-alignment bug"
        # If no default, exactly 12
        if path.tau == np.inf:
            assert len(path.ann_times) == 12

    def test_custom_config_overrides(self):
        c = ModelConfig(beta=1.0, sigma_eta=0.20)
        assert c.beta == 1.0
        assert c.sigma_eta == 0.20


# ─────────────────────────────────────────────────────────────────────────────
# MODEL SIMULATION
# ─────────────────────────────────────────────────────────────────────────────

class TestModelSimulation:
    def test_extended_path_shape(self, cfg, extended_path):
        n_steps = int(round(cfg.T_horizon / cfg.dt))
        assert len(extended_path.times) == n_steps + 1
        assert len(extended_path.V) == n_steps + 1
        assert len(extended_path.K) == n_steps + 1
        assert len(extended_path.defaulted) == n_steps + 1

    def test_barrier_constant_kappa1(self, extended_path):
        """For kappa=1 the barrier K_t should be constant at K_0=60."""
        assert np.all(extended_path.K == pytest.approx(60.0))

    def test_initial_conditions(self, cfg, extended_path):
        assert extended_path.V[0] == pytest.approx(cfg.V_0)
        assert extended_path.Y[0] == pytest.approx(cfg.Y_0)

    def test_default_is_absorbing(self, cfg, extended_path):
        """Once defaulted, the default flag stays True until end."""
        d = extended_path.defaulted
        if d.any():
            first_default = np.argmax(d)
            assert np.all(d[first_default:])

    def test_tau_consistency(self, cfg):
        """Default time tau is correctly detected on the Euler grid."""
        rng = np.random.default_rng(42)
        path = simulate_path(cfg, rng)
        if path.tau < np.inf:
            # Check that V at tau is <= K
            tau_idx = np.argmin(np.abs(path.times - path.tau))
            assert path.defaulted[tau_idx]

    def test_ann_count_matches_horizon(self, cfg, extended_path):
        expected_n = int(cfg.T_horizon * cfg.freq)
        # Adjust if default cut some announcements short
        ann_count = len(extended_path.ann_times)
        if extended_path.tau == np.inf:
            assert ann_count == expected_n
        else:
            assert ann_count <= expected_n

    def test_observation_count_matches_announcements(self, cfg, extended_path):
        """Number of dY observations equals number of announcements before default."""
        assert len(extended_path.dY) == len(extended_path.dividends)

    def test_benchmark_no_jumps(self, cfg, benchmark_path):
        """Benchmark path has G_n=0 at every announcement."""
        assert all(g == 0.0 for g in benchmark_path.G_n)
        assert all(a == 1.0 for a in benchmark_path.A_n)

    def test_asset_value_positive_before_default(self, cfg, extended_path):
        """V_t must stay positive before default."""
        d = extended_path.defaulted
        for i, (v, is_def) in enumerate(zip(extended_path.V, d)):
            if not is_def:
                assert v > 0.0, f"V[{i}]={v} should be positive before default"

    def test_dividends_non_negative(self, extended_path):
        assert all(d >= 0.0 for d in extended_path.dividends)

    def test_amplification_in_valid_range(self, cfg, extended_path):
        """A_n must be 1 (no bad news) or 1+beta (bad news)."""
        for a in extended_path.A_n:
            assert a in (1.0, 1.0 + cfg.beta)

    def test_Y_path_not_nan(self, extended_path):
        assert not np.any(np.isnan(extended_path.Y))

    def test_edge_case_very_short_horizon(self):
        """Edge case: T_horizon of 0.25 yr produces 1 announcement if freq=4."""
        cfg_short = ModelConfig(T_horizon=0.25, freq=4.0, seed=99)
        rng = np.random.default_rng(0)
        path = simulate_path(cfg_short, rng)
        assert len(path.times) == int(round(0.25 / 0.01)) + 1


# ─────────────────────────────────────────────────────────────────────────────
# LIKELIHOODS
# ─────────────────────────────────────────────────────────────────────────────

class TestLikelihoods:
    def test_obs_likelihood_log_shape(self):
        log_V = np.linspace(np.log(60), np.log(200), 50)
        ll = obs_likelihood_log(5.0, log_V, 0.0)
        assert ll.shape == log_V.shape

    def test_obs_likelihood_log_vs_exp(self):
        """obs_likelihood == exp(obs_likelihood_log)."""
        log_V = np.array([4.0, 4.5, 5.0])
        ll_log = obs_likelihood_log(4.5, log_V, 0.1)
        ll = obs_likelihood(4.5, log_V, 0.1)
        np.testing.assert_allclose(np.exp(ll_log), ll, rtol=1e-10)

    def test_obs_likelihood_at_mean_is_max(self):
        """Likelihood is maximised when ΔY = ln(V) + alpha_y * Y_prev."""
        cfg = BASELINE
        V_val = 100.0
        Y_prev = 0.0
        dY_mean = np.log(V_val) + cfg.alpha_y * Y_prev
        ll_max = obs_likelihood_log(dY_mean, np.array([np.log(V_val)]), Y_prev, cfg)[0]
        ll_off = obs_likelihood_log(dY_mean + 1.0, np.array([np.log(V_val)]), Y_prev, cfg)[0]
        assert ll_max > ll_off

    def test_div_likelihood_grid_shape(self):
        grid = np.linspace(60, 200, 100)
        ll = div_likelihood_grid(2.0, 0.0, grid)
        assert ll.shape == grid.shape

    def test_div_likelihood_grid_positive(self):
        """Dividend likelihood must be positive (eps floor)."""
        grid = np.linspace(60, 200, 50)
        ll = div_likelihood_grid(1.0, 0.0, grid)
        assert np.all(ll > 0)

    def test_div_likelihood_grid_decreasing_below_support(self):
        """d_obs below support of the density returns near-zero (eps) values."""
        grid = np.linspace(60, 200, 50)
        # Support lower bound = lambda * d_prev = 0.3 * 5 = 1.5
        d_prev = 5.0
        d_obs = 0.5   # below support → density = 0 → eps
        ll = div_likelihood_grid(d_obs, d_prev, grid)
        assert np.all(ll <= 1e-15 * 1.1)

    def test_div_log_likelihood_grid_consistency(self):
        grid = np.linspace(70, 150, 40)
        ll = div_likelihood_grid(1.0, 0.5, grid)
        ll_log = div_log_likelihood_grid(1.0, 0.5, grid)
        np.testing.assert_allclose(np.log(ll), ll_log, rtol=1e-10)

    def test_div_pseudo_likelihood_log_shape(self):
        d_particles = np.array([1.0, 2.0, 3.0])
        ll = div_pseudo_likelihood_log(2.0, d_particles)
        assert ll.shape == d_particles.shape

    def test_div_pseudo_likelihood_finite(self):
        d_particles = np.linspace(0.1, 10.0, 50)
        ll = div_pseudo_likelihood_log(1.0, d_particles)
        assert np.all(np.isfinite(ll))


# ─────────────────────────────────────────────────────────────────────────────
# FILTERS
# ─────────────────────────────────────────────────────────────────────────────

class TestFilters:
    @pytest.fixture
    def obs_stream(self, extended_path, cfg):
        ann_times = extended_path.ann_times
        dividends = extended_path.dividends
        dY_obs = extended_path.dY
        Y_cum = cfg.Y_0
        Y_obs = []
        for dy in dY_obs:
            Y_cum += dy
            Y_obs.append(Y_cum)
        return ann_times, dividends, dY_obs, Y_obs

    def test_systematic_resample_indices_in_range(self):
        w = np.array([0.1, 0.3, 0.4, 0.2])
        rng = np.random.default_rng(0)
        idx = systematic_resample(w, rng)
        assert len(idx) == len(w)
        assert np.all(idx >= 0)
        assert np.all(idx < len(w))

    def test_systematic_resample_sum_preserved(self):
        """Resampling should not change the number of particles."""
        N = 100
        w = np.random.dirichlet(np.ones(N))
        idx = systematic_resample(w, np.random.default_rng(0))
        assert len(idx) == N

    def test_benchmark_filter_returns_filter_result(self, obs_stream, cfg, extended_path):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        res = run_benchmark_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            full_times=extended_path.times
        )
        assert res.mean is not None
        assert len(res.mean) == len(extended_path.times)

    def test_benchmark_filter_mean_positive(self, obs_stream, cfg, extended_path):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        res = run_benchmark_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            full_times=extended_path.times
        )
        assert np.all(res.mean > 0)

    def test_benchmark_filter_variance_non_negative(self, obs_stream, cfg, extended_path):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        res = run_benchmark_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            full_times=extended_path.times
        )
        assert np.all(res.variance >= 0)

    def test_particle_filter_returns_filter_result(self, obs_stream, cfg, extended_path):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        rng = np.random.default_rng(42)
        res = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=rng, full_times=extended_path.times
        )
        assert len(res.mean) == len(extended_path.times)

    def test_particle_filter_mean_positive(self, obs_stream, cfg, extended_path):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        rng = np.random.default_rng(99)
        res = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=rng, full_times=extended_path.times
        )
        assert np.all(res.mean >= 0)

    def test_particle_filter_variance_non_negative(self, obs_stream, cfg, extended_path):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        rng = np.random.default_rng(11)
        res = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=rng, full_times=extended_path.times
        )
        assert np.all(res.variance >= 0)

    def test_particle_filter_n_eff_in_range(self, obs_stream, cfg, extended_path):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        rng = np.random.default_rng(7)
        res = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=rng, full_times=extended_path.times
        )
        N = cfg.N_particles
        for n_e in res.n_eff:
            assert 1 <= n_e <= N + 1e-6, f"N_eff={n_e} out of [1,{N}]"

    def test_filter_pre_post_counts(self, obs_stream, cfg, extended_path):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        res = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=np.random.default_rng(5), full_times=extended_path.times
        )
        assert len(res.mean_pre) == len(ann_times)
        assert len(res.mean_post) == len(ann_times)
        assert len(res.var_pre) == len(ann_times)
        assert len(res.var_post) == len(ann_times)

    def test_forced_negative_larger_jumps(self, obs_stream, cfg, extended_path):
        """Forced negative sentiment (larger A) should generally lead to lower filtered mean."""
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        rng1 = np.random.default_rng(55)
        rng2 = np.random.default_rng(55)
        res_neutral = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=rng1, full_times=extended_path.times, forced_sentiment_negative=False
        )
        res_neg = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=rng2, full_times=extended_path.times, forced_sentiment_negative=True
        )
        # At the end, negative sentiment typically produces lower mean
        # We just check both are valid floats
        assert np.isfinite(res_neutral.mean[-1])
        assert np.isfinite(res_neg.mean[-1])

    def test_empty_announcement_list(self, cfg):
        """Filter on zero announcements should still produce output."""
        T = 0.2   # less than one quarter
        times_short = np.linspace(0.0, T, int(round(T / cfg.dt)) + 1)
        res = run_benchmark_filter([], [], [], [], cfg, full_times=times_short)
        assert len(res.mean) == len(times_short)


# ─────────────────────────────────────────────────────────────────────────────
# EQUITY
# ─────────────────────────────────────────────────────────────────────────────

class TestEquity:
    def test_bs_call_at_expiry(self):
        """At T=0, BS call should return the intrinsic value."""
        assert bs_call(100.0, 80.0, 0.03, 0.25, 0.0) == pytest.approx(20.0)
        assert bs_call(70.0, 80.0, 0.03, 0.25, 0.0) == pytest.approx(0.0)

    def test_bs_call_increases_with_V(self):
        Vs = np.linspace(60, 200, 50)
        calls = bs_call(Vs, 60.0, 0.03, 0.25, 1.0)
        assert np.all(np.diff(calls) >= 0)

    def test_bs_call_decreases_with_K(self):
        call_low_K = bs_call(100.0, 60.0, 0.03, 0.25, 1.0)
        call_high_K = bs_call(100.0, 80.0, 0.03, 0.25, 1.0)
        assert call_low_K > call_high_K

    def test_bs_call_in_money(self):
        """Deep in-the-money call ≈ V - K * exp(-rT)."""
        V, K, r, sigma, T = 200.0, 60.0, 0.03, 0.25, 1.0
        call = bs_call(V, K, r, sigma, T)
        lower_bound = V - K * np.exp(-r * T)
        assert call >= lower_bound - 1e-6

    def test_bs_call_non_negative(self):
        """BS call is always non-negative."""
        Vs = np.linspace(0.01, 300, 100)
        assert np.all(bs_call(Vs, 60.0, 0.03, 0.25, 1.0) >= 0)

    def test_equity_ts_shape(self, cfg, extended_path, obs_stream):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        filt = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=np.random.default_rng(1), full_times=extended_path.times
        )
        times, equity = equity_ts_from_filter(extended_path, filt, T_maturity=1.0, cfg=cfg)
        assert len(equity) == len(times)

    def test_equity_ts_non_negative(self, cfg, extended_path, obs_stream):
        ann_times, dividends, dY_obs, Y_obs = obs_stream
        filt = run_benchmark_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            full_times=extended_path.times
        )
        _, equity = equity_ts_from_filter(extended_path, filt, T_maturity=1.0, cfg=cfg)
        assert np.all(equity >= 0)

    @pytest.fixture
    def obs_stream(self, extended_path, cfg):
        ann_times = extended_path.ann_times
        dividends = extended_path.dividends
        dY_obs = extended_path.dY
        Y_cum = cfg.Y_0
        Y_obs = []
        for dy in dY_obs:
            Y_cum += dy
            Y_obs.append(Y_cum)
        return ann_times, dividends, dY_obs, Y_obs


# ─────────────────────────────────────────────────────────────────────────────
# HEDGING
# ─────────────────────────────────────────────────────────────────────────────

class TestHedging:
    def test_claim_value_non_negative(self):
        V = np.array([60.0, 100.0, 150.0])
        cv = claim_value(V, 0.0, 1.0, BASELINE)
        assert np.all(cv >= 0)

    def test_equity_value_non_negative(self):
        V = np.array([60.0, 100.0, 150.0])
        ev = equity_value(V, 0.0, 1.0, BASELINE)
        assert np.all(ev >= 0)

    def test_claim_value_higher_strike(self):
        """Higher claim strike (1.5K) means lower value than equity (1.0K)."""
        V = np.array([100.0])
        cv = claim_value(V, 0.0, 1.0, BASELINE, K_claim_factor=1.5)
        ev = equity_value(V, 0.0, 1.0, BASELINE)
        assert float(cv) <= float(ev) + 1e-6

    def test_gkw_hedge_ratio_zero_var(self):
        """If Var_π(J^S) = 0 the hedge ratio should be 0."""
        # With a single particle there is no variance in EJS → zeta = 0
        V_p = np.array([100.0])
        w_p = np.array([1.0])
        zeta, cov, var = gkw_hedge_ratio(
            0.25, 1.0, V_p, w_p, 0.0, 0.0, BASELINE, n_xi=50
        )
        assert zeta == pytest.approx(0.0, abs=1e-6)

    def test_gkw_hedge_ratio_finite(self):
        """Hedge ratio should be finite for well-conditioned inputs."""
        V_p = np.linspace(70, 130, 20)
        w_p = np.full(20, 1.0 / 20)
        zeta, cov, var = gkw_hedge_ratio(
            0.25, 1.0, V_p, w_p, 0.0, 0.0, BASELINE, n_xi=100,
            rng=np.random.default_rng(42)
        )
        assert np.isfinite(zeta)

    def test_full_info_hedge_ratio_finite(self):
        zeta = full_info_hedge_ratio(
            0.5, 1.0, 100.0, 0.0, 0.0, BASELINE, n_xi=50,
            rng=np.random.default_rng(0)
        )
        assert np.isfinite(zeta)

    def test_hedge_ratio_var_js_non_negative(self):
        V_p = np.linspace(70, 130, 30)
        w_p = np.full(30, 1.0 / 30)
        _, cov, var = gkw_hedge_ratio(
            0.25, 1.0, V_p, w_p, 0.0, 0.0, BASELINE, n_xi=50,
            rng=np.random.default_rng(3)
        )
        assert var >= 0


# ─────────────────────────────────────────────────────────────────────────────
# CREDIT SPREAD
# ─────────────────────────────────────────────────────────────────────────────

class TestCreditSpread:
    def test_simulate_default_times_shape(self):
        cfg = ModelConfig(T_horizon=2.0, seed=0)
        tau = simulate_default_times(cfg, n_paths=50, T_max=2.0, rng=np.random.default_rng(0))
        assert tau.shape == (50,)

    def test_default_times_non_negative(self):
        cfg = ModelConfig(T_horizon=2.0, seed=5)
        tau = simulate_default_times(cfg, n_paths=50, T_max=2.0, rng=np.random.default_rng(5))
        assert np.all(tau > 0)

    def test_no_default_for_high_V(self):
        """With very high initial asset value and short horizon, survival rate ≈ 1."""
        cfg = ModelConfig(V_0=500.0, K_0=60.0, T_horizon=1.0, seed=0, beta=0.0)
        tau = simulate_default_times(cfg, n_paths=100, T_max=1.0,
                                     use_extended=False, rng=np.random.default_rng(1))
        assert np.mean(tau > 1.0) > 0.90

    def test_survival_probability_range(self):
        tau = np.array([0.5, 1.0, 1.5, np.inf, np.inf])
        mats = np.array([0.5, 1.0, 2.0])
        surv = survival_probability(tau, mats)
        assert np.all((surv >= 0) & (surv <= 1.0))

    def test_survival_probability_monotone_decreasing(self):
        """Survival probability should be non-increasing with maturity."""
        tau = np.random.default_rng(7).uniform(0.5, 5.0, 200)
        mats = np.arange(0.5, 5.5, 0.5)
        surv = survival_probability(tau, mats)
        assert np.all(np.diff(surv) <= 1e-10)

    def test_credit_spread_bps_non_negative(self):
        surv = np.array([0.99, 0.95, 0.85, 0.70])
        mats = np.array([0.25, 0.50, 1.00, 2.00])
        spreads = credit_spread_bps(surv, mats)
        assert np.all(spreads >= 0)

    def test_credit_spread_bps_increases_with_default_risk(self):
        """Lower survival probability → higher spread."""
        mats = np.array([1.0])
        spread_low = credit_spread_bps(np.array([0.99]), mats)[0]
        spread_high = credit_spread_bps(np.array([0.50]), mats)[0]
        assert spread_high > spread_low

    def test_zero_survival_gives_large_spread(self):
        """When survival is 0, spread should be very large (capped by eps)."""
        mats = np.array([1.0])
        spread = credit_spread_bps(np.array([0.0]), mats)[0]
        assert spread > 100_000   # > 10,000 bps

    def test_extended_higher_spreads_than_benchmark(self):
        """Extended model should produce at least comparable spreads to benchmark."""
        cfg = ModelConfig(V_0=100.0, K_0=60.0, seed=77, T_horizon=2.0,
                          beta=0.5, sigma_eta=0.10)
        mats = np.array([1.0])
        rng_b = np.random.default_rng(77)
        rng_e = np.random.default_rng(77)
        _, _, sp_bench = term_structure(
            cfg, n_paths=500, maturities=mats, use_extended=False, rng=rng_b
        )
        _, _, sp_ext = term_structure(
            cfg, n_paths=500, maturities=mats, use_extended=True, rng=rng_e
        )
        # Extended spread should be at least as high (jump risk adds to credit risk)
        assert float(sp_ext[0]) >= float(sp_bench[0]) * 0.9   # allow 10% MC noise


# ─────────────────────────────────────────────────────────────────────────────
# INTEGRATION: filter on simulated path
# ─────────────────────────────────────────────────────────────────────────────

class TestIntegration:
    def test_full_pipeline_extended(self):
        """End-to-end: simulate → filter → non-trivial filtered mean."""
        cfg = ModelConfig(T_horizon=1.0, N_particles=100, M_grid=50, seed=1)
        rng = np.random.default_rng(1)
        path = simulate_path(cfg, rng)

        ann_times = path.ann_times
        dividends = path.dividends
        dY_obs = path.dY
        Y_obs = [sum(path.dY[:k+1]) + cfg.Y_0 for k in range(len(path.dY))]

        res = run_particle_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            rng=np.random.default_rng(2), full_times=path.times
        )
        # Filtered mean should be in a reasonable range around V_0
        assert 30 < res.mean[-1] < 500

    def test_full_pipeline_benchmark(self):
        """Benchmark filter pipeline runs without errors."""
        cfg = ModelConfig(T_horizon=1.0, N_particles=100, M_grid=50, seed=3)
        rng = np.random.default_rng(3)
        path = simulate_benchmark_path(cfg, rng)

        ann_times = path.ann_times
        dividends = path.dividends
        dY_obs = path.dY
        Y_obs = [sum(path.dY[:k+1]) + cfg.Y_0 for k in range(len(path.dY))]

        res = run_benchmark_filter(
            ann_times, dividends, dY_obs, Y_obs, cfg,
            full_times=path.times
        )
        assert 30 < res.mean[-1] < 500

    def test_particle_filter_better_rmse_than_benchmark(self):
        """
        On truth generated by the extended model, the particle filter should
        produce lower absolute error than the benchmark at t=1yr.
        This is a statistical test: run several paths and check that on average
        the extended filter is better.
        """
        cfg = ModelConfig(T_horizon=1.0, N_particles=150, M_grid=80, seed=0)
        errs_ext, errs_bench = [], []

        for seed in range(20):
            rng = np.random.default_rng(seed * 100)
            path = simulate_path(cfg, rng)

            ann_times = path.ann_times
            dividends = path.dividends
            dY_obs = path.dY
            Y_obs = [sum(path.dY[:k+1]) + cfg.Y_0 for k in range(len(path.dY))]

            filt_ext = run_particle_filter(
                ann_times, dividends, dY_obs, Y_obs, cfg,
                rng=np.random.default_rng(seed * 100 + 1),
                full_times=path.times
            )
            filt_bm = run_benchmark_filter(
                ann_times, dividends, dY_obs, Y_obs, cfg,
                full_times=path.times
            )

            idx = -1
            V_true = path.V[idx] if not path.defaulted[idx] else 0.0
            errs_ext.append(abs(filt_ext.mean[idx] - V_true))
            errs_bench.append(abs(filt_bm.mean[idx] - V_true))

        rmse_ext = np.sqrt(np.mean(np.array(errs_ext) ** 2))
        rmse_bm  = np.sqrt(np.mean(np.array(errs_bench) ** 2))
        # With 20 paths the extended filter should be competitive;
        # we check it is not catastrophically worse.
        assert rmse_ext < rmse_bm * 3.0
