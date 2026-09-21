"""ODE coefficient functions for the two-state Markovian pricing equation.

All array-valued functions accept p as a np.ndarray and return np.ndarray.
Scalar helpers accept only params and return a Python float.
"""

import numpy as np
from .params import ModelParams


# ---------------------------------------------------------------------------
# Scalar helpers (depend only on params)
# ---------------------------------------------------------------------------

def delta_g(params: ModelParams) -> float:
    """Return Delta_g = g1 - g2."""
    return params.g1 - params.g2


def eta(params: ModelParams) -> float:
    """Return eta = (1 - gamma) * Delta_g."""
    return (1.0 - params.gamma) * delta_g(params)


def kappa(params: ModelParams) -> float:
    """Return kappa = delta*theta + gamma*(1-gamma)*sigma^2/2."""
    return params.kappa()


# ---------------------------------------------------------------------------
# Array-valued coefficient functions
# ---------------------------------------------------------------------------

def g_p(p: np.ndarray, params: ModelParams) -> np.ndarray:
    """Expected growth at belief p: g(p) = g2 + p * Delta_g."""
    return params.g2 + p * delta_g(params)


def A_p(p: np.ndarray, params: ModelParams) -> np.ndarray:
    """Filter drift: A(p) = -p*(1-p)*Delta_g."""
    return -p * (1.0 - p) * delta_g(params)


def alpha_p(p: np.ndarray, params: ModelParams) -> np.ndarray:
    """Diffusion coefficient: alpha(p) = A(p)^2 / (2*sigma^2).

    Equivalently: alpha(p) = (Delta_g^2 / (2*sigma^2)) * p^2*(1-p)^2.
    """
    dg = delta_g(params)
    return (dg ** 2 / (2.0 * params.sigma ** 2)) * p ** 2 * (1.0 - p) ** 2


def alpha_pp(p: np.ndarray, params: ModelParams) -> np.ndarray:
    """Second derivative of alpha analytically.

    alpha(p) = (Delta_g^2/(2*sigma^2)) * f(p),  f(p) = p^4 - 2p^3 + p^2
    f''(p) = 12*p^2 - 12*p + 2
    """
    dg = delta_g(params)
    coeff = dg ** 2 / (2.0 * params.sigma ** 2)
    return coeff * (12.0 * p ** 2 - 12.0 * p + 2.0)


def beta_p(p: np.ndarray, params: ModelParams) -> np.ndarray:
    """Drift coefficient: beta(p) = lam21*(1-p) - lam12*p + eta*p*(1-p)."""
    eta_val = eta(params)
    return params.lam21 * (1.0 - p) - params.lam12 * p + eta_val * p * (1.0 - p)


def beta_pp(p: np.ndarray, params: ModelParams) -> np.ndarray:
    """First derivative of beta: beta'(p) = -lam21 - lam12 + eta*(1 - 2p)."""
    eta_val = eta(params)
    return np.full_like(p, -params.lam21 - params.lam12) + eta_val * (1.0 - 2.0 * p)


def c_p(p: np.ndarray, params: ModelParams) -> np.ndarray:
    """Running cost coefficient: c(p) = kappa - (1-gamma)*g(p)."""
    return kappa(params) - (1.0 - params.gamma) * g_p(p, params)


def chi_p(p: np.ndarray, params: ModelParams) -> np.ndarray:
    """Sharpe-ratio component: chi(p) = p*(1-p)*Delta_g / sigma."""
    return p * (1.0 - p) * delta_g(params) / params.sigma
