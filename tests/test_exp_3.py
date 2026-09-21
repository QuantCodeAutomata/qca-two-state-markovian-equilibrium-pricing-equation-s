"""Tests for Experiment 3: Physical-measure simulation of beliefs, dividends, stock prices."""

import sys
import pytest
import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, "/workspace/project")
from src.params import calibration_A
from src.ode_functions import delta_g, chi_p
from src.transforms import compute_affine_exact


# ---------------------------------------------------------------------------
# Logit transform helpers
# ---------------------------------------------------------------------------

def logit(p):
    return np.log(p / (1.0 - p))

def sigmoid(y):
    return 1.0 / (1.0 + np.exp(-y))


# ---------------------------------------------------------------------------
# Physical dynamics helper functions
# ---------------------------------------------------------------------------

def B_phys(p, params):
    """Physical drift of beliefs: lambda21*(1-p) - lambda12*p."""
    return params.lam21 * (1.0 - p) - params.lam12 * p


def chi_fn(p, params):
    """Diffusion coefficient of beliefs: p*(1-p)*Dg/sigma."""
    Dg = delta_g(params)
    return p * (1.0 - p) * Dg / params.sigma


def logit_drift_physical(y, params):
    """Physical drift of y = logit(p) via Itô's lemma."""
    p = sigmoid(y)
    Dg_sig = delta_g(params) / params.sigma
    drift_y = B_phys(p, params) / (p * (1.0 - p)) + 0.5 * Dg_sig**2 * (2.0 * p - 1.0)
    return drift_y


# ---------------------------------------------------------------------------
# Tests for basic simulation logic
# ---------------------------------------------------------------------------

def test_logit_transform_roundtrip():
    """logit and sigmoid should be exact inverses."""
    p = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    y = logit(p)
    p_back = sigmoid(y)
    np.testing.assert_allclose(p_back, p, atol=1e-12)


def test_belief_stays_in_0_1():
    """Logit-Euler simulation should keep beliefs in (0,1)."""
    params = calibration_A()
    rng = np.random.default_rng(42)
    n_paths = 1000
    n_steps = 200
    dt = 1.0 / n_steps
    y = np.full(n_paths, logit(0.5))
    Dg_sig = delta_g(params) / params.sigma

    for _ in range(n_steps):
        Z = rng.standard_normal(n_paths)
        p = np.clip(sigmoid(y), 1e-7, 1.0 - 1e-7)
        drift = B_phys(p, params) / (p * (1.0 - p)) + 0.5 * Dg_sig**2 * (2.0 * p - 1.0)
        y += drift * dt + Dg_sig * np.sqrt(dt) * Z

    p_final = sigmoid(y)
    assert np.all(p_final > 0) and np.all(p_final < 1), "Beliefs left (0,1)"
    assert np.all(np.isfinite(p_final)), "Non-finite beliefs"


def test_dividend_log_euler_positive():
    """Log-Euler dividend simulation should produce positive dividends."""
    params = calibration_A()
    rng = np.random.default_rng(42)
    n_paths = 100
    n_steps = 100
    dt = 0.1 / n_steps
    sigma = params.sigma

    logD = np.zeros(n_paths)
    p = np.full(n_paths, 0.5)
    g = params.g2 + p * delta_g(params)

    for _ in range(n_steps):
        Z = rng.standard_normal(n_paths)
        logD += (g - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

    D = np.exp(logD)
    assert np.all(D > 0), "Dividends must be positive"
    assert np.all(np.isfinite(D)), "Non-finite dividends"


def test_varphi_bounded_affine():
    """Under theta=1, varphi(p) = a + b*p is bounded in [a, a+b]."""
    params = calibration_A()
    a, b = compute_affine_exact(params)
    assert a > 0, "Intercept a must be positive"
    assert b > 0, "Slope b must be positive (eta > 0)"
    # Check on a dense grid
    p_grid = np.linspace(0, 1, 1000)
    varphi = a + b * p_grid
    assert np.all(varphi >= a - 1e-12)
    assert np.all(varphi <= a + b + 1e-12)


def test_valuation_ratio_bounded_simulation():
    """Simulated Q_t = varphi(p_t) stays within [varphi(0), varphi(1)] for affine case."""
    params = calibration_A()
    a, b = compute_affine_exact(params)
    rng = np.random.default_rng(99)
    n_paths = 200
    n_steps = 1000
    dt = 10.0 / n_steps
    Dg_sig = delta_g(params) / params.sigma

    p0 = 0.5
    y = np.full(n_paths, logit(p0))

    Q_min_global = np.inf
    Q_max_global = -np.inf

    for _ in range(n_steps):
        Z = rng.standard_normal(n_paths)
        p = np.clip(sigmoid(y), 1e-7, 1.0 - 1e-7)
        drift = B_phys(p, params) / (p * (1.0 - p)) + 0.5 * Dg_sig**2 * (2.0 * p - 1.0)
        y += drift * dt + Dg_sig * np.sqrt(dt) * Z
        p_now = np.clip(sigmoid(y), 0.0, 1.0)
        Q = a + b * p_now
        Q_min_global = min(Q_min_global, float(np.min(Q)))
        Q_max_global = max(Q_max_global, float(np.max(Q)))

    # Q must stay within [a, a+b]
    assert Q_min_global >= a - 0.01, f"Q went below a={a}: min={Q_min_global}"
    assert Q_max_global <= a + b + 0.01, f"Q went above a+b={a+b}: max={Q_max_global}"


def test_conditional_mean_convergence():
    """E[Q_t | p0] should approach long-run mean as t increases."""
    params = calibration_A()
    a, b = compute_affine_exact(params)
    rng = np.random.default_rng(7)
    n_paths = 2000
    n_steps = 2000
    T = 50.0
    dt = T / n_steps
    Dg_sig = delta_g(params) / params.sigma

    # long-run stationary mean of p under physical measure
    # For symmetric lambda12=lambda21, E_infty[p] = lambda21/(lambda12+lambda21) = 0.5
    lam12 = params.lam12
    lam21 = params.lam21
    p_stationary = lam21 / (lam12 + lam21)
    Q_long_run = a + b * p_stationary

    p = np.full(n_paths, 0.5)
    y = logit(p)
    Q_late = np.zeros(n_paths)

    for t in range(n_steps):
        Z = rng.standard_normal(n_paths)
        p_arr = np.clip(sigmoid(y), 1e-7, 1.0 - 1e-7)
        drift = B_phys(p_arr, params) / (p_arr * (1.0 - p_arr)) + 0.5 * Dg_sig**2 * (2.0 * p_arr - 1.0)
        y += drift * dt + Dg_sig * np.sqrt(dt) * Z
        if t == n_steps - 1:
            p_final = np.clip(sigmoid(y), 0.0, 1.0)
            Q_late = a + b * p_final

    Q_mean_late = float(np.mean(Q_late))
    # Should be close to the long-run mean (within 5%)
    assert abs(Q_mean_late - Q_long_run) / Q_long_run < 0.05, (
        f"Long-run Q mean={Q_mean_late:.4f}, expected ≈{Q_long_run:.4f}"
    )


# ---------------------------------------------------------------------------
# chi and B_phys boundary tests
# ---------------------------------------------------------------------------

def test_chi_zero_at_0_and_1():
    """chi(0) = chi(1) = 0 (boundary degeneracy)."""
    params = calibration_A()
    assert abs(chi_fn(0.0, params)) < 1e-14
    assert abs(chi_fn(1.0, params)) < 1e-14


def test_B_phys_direction():
    """B_phys should be positive at p near 0 and negative near 1 for equal intensities."""
    params = calibration_A()
    assert B_phys(0.1, params) > 0, "B_phys should be positive at low p"
    assert B_phys(0.9, params) < 0, "B_phys should be negative at high p"


def test_mean_reversion():
    """B_phys should have a zero at the stationary mean belief."""
    params = calibration_A()
    # Stationary mean of p: lambda21/(lambda12+lambda21)
    p_mean = params.lam21 / (params.lam12 + params.lam21)
    B_at_mean = B_phys(p_mean, params)
    assert abs(B_at_mean) < 1e-10, f"B_phys at p_mean={p_mean:.4f}: {B_at_mean}"
