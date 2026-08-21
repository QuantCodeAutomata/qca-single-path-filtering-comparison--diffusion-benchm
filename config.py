"""
Baseline parameters for the structural credit-risk model under incomplete information
with predictable disclosure jumps.  All values are taken from the experiment description.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    # ---- Risk-free rate and latent-dynamics ----
    r: float = 0.03           # risk-free rate
    mu_V: float = 0.05        # risk-neutral drift of firm value
    sigma_V: float = 0.25     # firm-value volatility

    # ---- Initial conditions ----
    V_0: float = 100.0        # initial firm value
    K_0: float = 60.0         # initial liability (barrier)
    Y_0: float = 0.0          # initial cumulative signal
    d_0: float = 0.0          # initial dividend state

    # ---- Liability dynamics ----
    kappa: float = 1.0        # liability sensitivity; kappa=1 => K_t constant at K_0

    # ---- Dividend parameters ----
    lam: float = 0.3          # dividend persistence (lambda in the paper)
    # delta_n ~ Beta(1, 20)   (drawn per announcement)

    # ---- Jump amplification ----
    beta: float = 0.5         # amplification coefficient
    y_bar: float = 5.0        # sentiment threshold

    # ---- Observation process ----
    sigma_eta: float = 0.10   # observation noise std
    alpha_y: float = 0.1      # signal auto-correlation

    # ---- Announcement schedule ----
    freq: float = 4.0         # announcements per year (quarterly = 4)

    # ---- Simulation grid ----
    dt: float = 0.01          # Euler time step (years)
    T_horizon: float = 2.0    # simulation horizon (years)

    # ---- Particle filter ----
    N_particles: int = 2000   # number of particles (Algorithm 2)
    resample_threshold: float = 1 / 3  # resample when N_eff < N*threshold
    epsilon_floor: float = 1e-8       # floor for log transforms

    # ---- Benchmark grid filter ----
    M_grid: int = 400         # grid points for Algorithm 1
    V_grid_lo: float = 48.0   # lower bound = 0.8 * K_0
    V_grid_hi: float = 200.0  # upper bound  = 2 * V_0

    # ---- Monte-Carlo paths ----
    n_paths: int = 1000       # paths for multi-path experiments

    # ---- Random seed ----
    seed: int = 42

    @property
    def announcement_step(self) -> float:
        """Interval between announcements (years)."""
        return 1.0 / self.freq

    def announcement_times(self, T: float | None = None) -> List[float]:
        """All announcement times in [0, T_horizon], each snapped to the nearest Euler grid point.

        Non-quarter frequencies (monthly, weekly) produce ideal times like 1/12 or 1/52
        that do not fall on the dt=0.01 grid.  The simulation loop compares grid times
        against this set, so any misalignment silently prevents announcements from firing.
        Snapping to grid index k = round(t_ideal / dt) and computing round(k*dt, 10)
        guarantees every returned time matches exactly one grid step.
        """
        horizon = T if T is not None else self.T_horizon
        seen: set = set()
        times: List[float] = []
        t_ideal = self.announcement_step
        while t_ideal <= horizon + 1e-12:
            k = round(t_ideal / self.dt)          # nearest grid index
            t_snapped = round(k * self.dt, 10)    # matches round(linspace_time, 10)
            if t_snapped <= horizon + 1e-12 and t_snapped not in seen:
                seen.add(t_snapped)
                times.append(t_snapped)
            t_ideal += self.announcement_step
        return sorted(times)


# Singleton baseline config
BASELINE = ModelConfig()
