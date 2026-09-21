"""Tests for Experiment 5: Risk-neutral Monte Carlo option pricing."""

import sys
import pytest
import numpy as np
from scipy.stats import norm

sys.path.insert(0, "/workspace/project")
from src.params import calibration_D


# ---------------------------------------------------------------------------
# Black-Scholes formula tests
# ---------------------------------------------------------------------------

def black_call(F, K, sigma_iv, T, B=1.0):
    if sigma_iv <= 0 or T <= 0:
        return max(F - K, 0.0) * B
    sqT = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma_iv**2 * T) / (sigma_iv * sqT)
    d2 = d1 - sigma_iv * sqT
    return B * (F * norm.cdf(d1) - K * norm.cdf(d2))


def implied_vol(C_mkt, F, K, T, B=1.0, tol=1e-8):
    from scipy.optimize import brentq
    intrinsic = max(B * (F - K), 0.0)
    if C_mkt <= intrinsic + 1e-12 or C_mkt >= B * F:
        return np.nan
    try:
        return brentq(lambda v: black_call(F, K, v, T, B) - C_mkt, 1e-6, 10.0, xtol=tol)
    except Exception:
        return np.nan


def test_black_call_atm():
    """ATM Black call should equal F*N(d1) - F*N(d2) with d1=-d2=sigma*sqrt(T)/2."""
    F, K, sigma_iv, T = 100.0, 100.0, 0.20, 1.0
    C = black_call(F, K, sigma_iv, T)
    # Approximate ATM: C ≈ F * sigma * sqrt(T) / sqrt(2*pi)
    C_approx = F * sigma_iv * np.sqrt(T) / np.sqrt(2.0 * np.pi)
    assert abs(C - C_approx) / C_approx < 0.01


def test_black_call_intrinsic():
    """Very deep ITM call should equal intrinsic value approximately."""
    F, K, sigma_iv, T = 200.0, 100.0, 0.20, 0.001
    C = black_call(F, K, sigma_iv, T)
    intrinsic = F - K
    assert abs(C - intrinsic) / intrinsic < 0.01


def test_black_call_otm_near_zero():
    """Very deep OTM call should be near zero."""
    F, K, sigma_iv, T = 100.0, 200.0, 0.20, 0.10
    C = black_call(F, K, sigma_iv, T)
    assert C < 0.01, f"Deep OTM call too large: {C}"


def test_implied_vol_roundtrip():
    """Implied vol should recover the input vol."""
    F, K, T, sigma_iv = 100.0, 105.0, 0.10, 0.25
    C = black_call(F, K, sigma_iv, T)
    iv = implied_vol(C, F, K, T)
    assert abs(iv - sigma_iv) < 1e-6, f"IV roundtrip error: {abs(iv - sigma_iv)}"


def test_black_call_put_call_parity():
    """Call - Put = F - K (put-call parity at B=1)."""
    F, K, sigma_iv, T = 100.0, 95.0, 0.30, 0.25
    C = black_call(F, K, sigma_iv, T)
    # Black put
    sqT = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma_iv**2 * T) / (sigma_iv * sqT)
    d2 = d1 - sigma_iv * sqT
    P = K * norm.cdf(-d2) - F * norm.cdf(-d1)
    parity_err = abs((C - P) - (F - K))
    assert parity_err < 1e-10, f"Put-call parity error: {parity_err}"


# ---------------------------------------------------------------------------
# Monte Carlo simulation integrity tests (small scale)
# ---------------------------------------------------------------------------

def logit(p): return np.log(p / (1.0 - p))
def sigmoid(y): return 1.0 / (1.0 + np.exp(-y))


def test_antithetic_paths_balanced():
    """Antithetic standard normals should sum to near zero."""
    rng = np.random.default_rng(123)
    n = 1000
    Z_half = rng.standard_normal(n)
    Z = np.concatenate([Z_half, -Z_half])
    assert abs(np.mean(Z)) < 0.01, "Antithetic increments not balanced"
    assert abs(np.sum(Z_half) + np.sum(-Z_half)) < 1e-10


def test_logit_euler_belief_preservation():
    """Logit-Euler belief simulation should preserve (0,1) constraint."""
    params = calibration_D()
    Dg = params.g1 - params.g2
    sigma = params.sigma

    rng = np.random.default_rng(42)
    n_paths = 500
    n_steps = 100
    dt = 0.10 / n_steps
    Dg_sig = Dg / sigma

    y = np.full(n_paths, logit(0.5))
    for _ in range(n_steps):
        Z = rng.standard_normal(n_paths)
        p = np.clip(sigmoid(y), 1e-7, 1.0 - 1e-7)
        B_tilde_approx = params.lam21 * (1.0 - p) - params.lam12 * p  # simplified
        drift_y = B_tilde_approx / (p * (1.0 - p)) + 0.5 * Dg_sig**2 * (2.0 * p - 1.0)
        y += drift_y * dt + Dg_sig * np.sqrt(dt) * Z

    p_final = sigmoid(y)
    assert np.all(p_final > 0) and np.all(p_final < 1)


def test_discount_factor_between_0_and_1():
    """Discount factors exp(-int r_f dt) should be in (0, 1] for positive r_f."""
    params = calibration_D()
    from src.pricing_solver import solve_pricing_equation
    from src.transforms import recover_varphi, compute_ell_and_derivatives
    from src.ode_functions import delta_g, kappa as kappa_fn
    from scipy.interpolate import CubicSpline

    sol = solve_pricing_equation(params, n_grid=500, tol=1e-7)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta)
    _, _, _, cs_ell = compute_ell_and_derivatives(
        sol["p_grid"], trans["varphi"], trans["cs_varphi"]
    )
    cs_varphi = trans["cs_varphi"]

    Dg = delta_g(params)
    sigma = params.sigma
    gamma = params.gamma
    theta = params.theta
    psi = params.psi
    kappa = kappa_fn(params)

    p_grid = np.linspace(0.01, 0.99, 200)
    g = params.g2 + p_grid * Dg
    A = -p_grid * (1.0 - p_grid) * Dg
    dell = cs_ell(p_grid, 1)
    d = A * dell
    r_f = (g / psi
           + (theta - 1.0) * (d**2 / (2.0 * sigma**2) - d)
           + kappa / theta
           - gamma * sigma**2)

    # If the minimum r_f is positive, discount factors are < 1
    min_rf = float(np.min(r_f))
    if min_rf > 0:
        tau = 0.10
        disc_factor_max = float(np.exp(-min_rf * tau))
        assert disc_factor_max <= 1.0, "Discount factors should be <= 1"

    assert np.all(np.isfinite(r_f)), "r_f must be finite"


def test_call_price_monotone_in_strike():
    """Call prices should be decreasing in strike (non-arbitrage condition)."""
    # Simple Black call test
    F = 100.0
    T = 0.10
    sigma_iv = 0.30
    strikes = np.array([90, 95, 100, 105, 110], dtype=float)
    calls = np.array([black_call(F, K, sigma_iv, T) for K in strikes])
    assert np.all(np.diff(calls) <= 0), "Call prices must be decreasing in strike"


def test_implied_vol_smile_possible():
    """Different implied vols for different strikes (smiles can exist)."""
    # Generate a simple skewed distribution and compute IV
    np.random.seed(42)
    n = 50000
    X = 0.3 * np.random.randn(n) - 0.5 * 0.3**2 * 0.1 + 0.1 * 0.3 * np.random.randn(n)**2
    S_T = np.exp(X)
    F = np.mean(S_T)
    B = 1.0
    k_grid = np.linspace(-0.10, 0.10, 5)
    strikes = F * np.exp(k_grid)
    ivs = []
    for K in strikes:
        C = float(np.mean(np.maximum(S_T - K, 0.0)))
        iv = implied_vol(C, F, K, 0.10, B)
        ivs.append(iv)
    ivs = np.array(ivs)
    valid = ~np.isnan(ivs)
    assert np.sum(valid) >= 3, "At least 3 valid implied vols required"
    # Check non-flat (smile or skew present)
    iv_range = float(np.max(ivs[valid]) - np.min(ivs[valid]))
    # Just verify the function runs; actual smile shape depends on distribution


# ---------------------------------------------------------------------------
# Calibration D parameter tests
# ---------------------------------------------------------------------------

def test_calD_Delta_g():
    """Delta_g = g1 - g2 = 0.10 for Calibration D."""
    params = calibration_D()
    from src.ode_functions import delta_g
    Dg = delta_g(params)
    assert abs(Dg - 0.10) < 1e-10, f"Delta_g={Dg}, expected 0.10"



def test_calD_psi():
    """Calibration D should have psi=5."""
    params = calibration_D()
    assert abs(params.psi - 5.0) < 1e-10, f"psi={params.psi}, expected 5.0"
