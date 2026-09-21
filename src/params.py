"""Model parameters for the two-state Markovian equilibrium pricing model."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class ModelParams:
    """Parameters for the two-state Markovian model with Epstein-Zin preferences.

    Fields
    ------
    delta  : subjective discount rate
    gamma  : risk aversion coefficient
    theta  : EZ aggregator parameter (primary; encodes IES via psi = 1/(1 - 1/theta))
    sigma  : signal noise volatility
    g1     : growth rate in state 1
    g2     : growth rate in state 2
    lam12  : intensity of transition from state 1 to state 2
    lam21  : intensity of transition from state 2 to state 1
    """

    delta: float
    gamma: float
    theta: float
    sigma: float
    g1: float
    g2: float
    lam12: float
    lam21: float

    # ------------------------------------------------------------------
    # Derived scalars
    # ------------------------------------------------------------------

    @property
    def psi(self) -> float:
        """Elasticity of intertemporal substitution: psi = 1 / (1 - (1-gamma)/theta).

        This follows the EZ parameterisation used in the paper where
        psi(theta) = (1 - (1-gamma)/theta)^{-1}, consistent with Calibrations B and D.
        """
        denom = 1.0 - (1.0 - self.gamma) / self.theta
        if abs(denom) < 1e-14:
            return float("inf")
        return 1.0 / denom

    @property
    def kappa_B(self) -> float:
        """Calibration-B override for kappa: 0.125 + 0.025*theta."""
        return 0.125 + 0.025 * self.theta

    # ------------------------------------------------------------------
    # Methods
    # ------------------------------------------------------------------

    def kappa(self) -> float:
        """Return kappa = delta*theta + gamma*(1-gamma)*sigma^2/2."""
        return self.delta * self.theta + self.gamma * (1.0 - self.gamma) * self.sigma ** 2 / 2.0

    def check_admissibility(self, p_grid: np.ndarray) -> None:
        """Assert parameter admissibility conditions on p_grid.

        Checks:
          - Delta_g = g1 - g2 > 0
          - lam12 > 0, lam21 > 0
          - min_{p in p_grid} c(p) > 0
        """
        from .ode_functions import c_p  # local import to avoid circular dependency

        delta_g = self.g1 - self.g2
        assert delta_g > 0, f"Delta_g = {delta_g} must be positive"
        assert self.lam12 > 0, f"lam12 = {self.lam12} must be positive"
        assert self.lam21 > 0, f"lam21 = {self.lam21} must be positive"

        c_vals = c_p(p_grid, self)
        assert np.min(c_vals) > 0, (
            f"c(p) must be positive everywhere; min = {np.min(c_vals):.6g}"
        )


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def calibration_A() -> ModelParams:
    """Calibration A: theta=1 (expected utility benchmark), Delta_g=0.25."""
    return ModelParams(
        delta=0.025,
        gamma=0.8,
        theta=1.0,
        sigma=1.25,
        g1=0.25,
        g2=0.0,
        lam12=0.04,
        lam21=0.04,
    )


def calibration_B(theta: float) -> ModelParams:
    """Calibration B: Epstein-Zin with varying theta, same cross-section as A.

    The field kappa_B = 0.125 + 0.025*theta is exposed as a property
    for reference; c_p uses the standard kappa formula.
    """
    return ModelParams(
        delta=0.025,
        gamma=0.8,
        theta=theta,
        sigma=1.25,
        g1=0.25,
        g2=0.0,
        lam12=0.04,
        lam21=0.04,
    )


def calibration_C(theta: float) -> ModelParams:
    """Calibration C: asset-pricing moments calibration with varying theta."""
    return ModelParams(
        delta=0.049,
        gamma=0.75,
        theta=theta,
        sigma=0.49,
        g1=0.21,
        g2=0.0,
        lam12=0.052,
        lam21=0.059,
    )


def calibration_D() -> ModelParams:
    """Calibration D: business-cycle calibration with psi=5 (theta=0.25 stored directly)."""
    return ModelParams(
        delta=0.06,
        gamma=0.8,
        theta=0.25,
        sigma=0.04,
        g1=0.05,
        g2=-0.05,
        lam12=0.05,
        lam21=0.05,
    )
