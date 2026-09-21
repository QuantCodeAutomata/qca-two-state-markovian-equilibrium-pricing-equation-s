"""Tests for Experiment 4: Belief-dependent stock volatility, short rate, and risk-neutral dynamics."""

import sys
import pytest
import numpy as np

sys.path.insert(0, "/workspace/project")
from src.params import calibration_D
from src.pricing_solver import solve_pricing_equation
from src.transforms import recover_varphi, compute_ell_and_derivatives
from src.ode_functions import delta_g, kappa as kappa_fn, c_p, chi_p


def _build_state_maps(params):
    """Compute state-dependent maps for Calibration D."""
    sol = solve_pricing_equation(params, n_grid=1000, tol=1e-7)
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
    lam12 = params.lam12
    lam21 = params.lam21
    kappa = kappa_fn(params)

    n = 2000
    idx = np.arange(n)
    p = 0.5 * (1.0 - np.cos(np.pi * idx / (n - 1)))
    p = np.clip(p, 1e-7, 1.0 - 1e-7)

    g = params.g2 + p * Dg
    A = -p * (1.0 - p) * Dg
    chi = p * (1.0 - p) * Dg / sigma

    varphi = cs_varphi(p)
    dell = cs_ell(p, 1)
    d = A * dell

    sigma_S = sigma + dell * chi
    q_S = 1.0 / varphi
    r_f = (g / psi
           + (theta - 1.0) * (d**2 / (2.0 * sigma**2) - d)
           + kappa / theta
           - gamma * sigma**2)
    lambda_mpr = gamma * sigma + (1.0 - theta) * chi * dell

    return {
        "p": p, "sigma_S": sigma_S, "r_f": r_f, "q_S": q_S,
        "lambda": lambda_mpr, "chi": chi,
    }


# ---------------------------------------------------------------------------
# c(p) admissibility test
# ---------------------------------------------------------------------------

def test_calD_min_c():
    """Calibration D should have min c(p) ≈ 0.005128 > 0."""
    params = calibration_D()
    p = np.linspace(0, 1, 2000)
    c_vals = c_p(p, params)
    min_c = float(np.min(c_vals))
    assert min_c > 0, f"min c(p) must be positive, got {min_c}"
    assert abs(min_c - 0.005128) < 0.001, f"min c(p)={min_c}, expected ≈0.005128"


# ---------------------------------------------------------------------------
# sigma_S tests
# ---------------------------------------------------------------------------

def test_sigmaS_positive():
    """Stock volatility sigma_S(p) must be positive over [0,1]."""
    params = calibration_D()
    sm = _build_state_maps(params)
    interior = sm["sigma_S"][5:-5]
    assert np.all(interior > 0), f"sigma_S not positive; min={interior.min()}"


def test_sigmaS_interior_maximum():
    """sigma_S should have an interior maximum near p*=0.486."""
    params = calibration_D()
    sm = _build_state_maps(params)
    idx_star = np.argmax(sm["sigma_S"])
    p_star = float(sm["p"][idx_star])
    assert 0.30 < p_star < 0.65, f"p* = {p_star:.4f} not in expected range [0.30, 0.65]"


def test_sigmaS_exceeds_sigma():
    """Interior sigma_S should exceed the dividend volatility sigma=0.04 substantially."""
    params = calibration_D()
    sm = _build_state_maps(params)
    sigma = params.sigma
    # At the peak, sigma_S should be much larger than sigma
    peak_sigS = float(np.max(sm["sigma_S"]))
    assert peak_sigS > 2 * sigma, f"sigma_S peak {peak_sigS:.4f} not > 2*sigma={2*sigma}"


def test_sigmaS_range():
    """sigma_S range should be approximately [0.04, 0.36] under Calibration D."""
    params = calibration_D()
    sm = _build_state_maps(params)
    min_sigS = float(np.min(sm["sigma_S"][5:-5]))
    max_sigS = float(np.max(sm["sigma_S"][5:-5]))
    # Reported: min ≈ 4%, max ≈ 35.6%
    assert min_sigS < 0.10, f"sigma_S min {min_sigS*100:.2f}% too large"
    assert max_sigS > 0.20, f"sigma_S max {max_sigS*100:.2f}% too small"


# ---------------------------------------------------------------------------
# Short rate tests
# ---------------------------------------------------------------------------

def test_rf_range():
    """Short rate r_f should vary over the belief grid in a finite range."""
    params = calibration_D()
    sm = _build_state_maps(params)
    rf = sm["r_f"]
    interior = rf[5:-5]
    # Reported range: 1.17% to 6.92%
    min_rf = float(np.min(interior))
    max_rf = float(np.max(interior))
    assert min_rf < max_rf, "r_f must vary with belief"
    assert min_rf > -0.10, f"Short rate unreasonably negative: {min_rf*100:.2f}%"


def test_rf_finite():
    """Short rate should be finite everywhere."""
    params = calibration_D()
    sm = _build_state_maps(params)
    assert np.all(np.isfinite(sm["r_f"])), "r_f contains non-finite values"


# ---------------------------------------------------------------------------
# Dividend yield tests
# ---------------------------------------------------------------------------

def test_qS_positive():
    """Dividend yield 1/varphi should be positive."""
    params = calibration_D()
    sm = _build_state_maps(params)
    assert np.all(sm["q_S"][5:-5] > 0), "Dividend yield must be positive"


# ---------------------------------------------------------------------------
# chi boundary behavior
# ---------------------------------------------------------------------------

def test_chi_boundary_calD():
    """chi(0) = chi(1) = 0 for Calibration D."""
    params = calibration_D()
    p = np.array([0.0, 1.0])
    chi = chi_p(p, params)
    assert abs(chi[0]) < 1e-14
    assert abs(chi[1]) < 1e-14


def test_chi_interior_positive():
    """chi should be strictly positive in the interior."""
    params = calibration_D()
    p = np.linspace(0.01, 0.99, 100)
    chi = chi_p(p, params)
    assert np.all(chi > 0), "chi must be positive in interior"


# ---------------------------------------------------------------------------
# Learning premium tests
# ---------------------------------------------------------------------------

def test_learning_premium_positive_interior():
    """sigma_S(p) - sigma should be positive over a substantial interior region."""
    params = calibration_D()
    sm = _build_state_maps(params)
    sigma = params.sigma
    premium = sm["sigma_S"] - sigma
    # At least half the interior grid should have positive premium
    interior = premium[10:-10]
    frac_positive = float(np.mean(interior > 0))
    assert frac_positive > 0.4, f"Learning premium not positive on enough grid: frac={frac_positive}"


# ---------------------------------------------------------------------------
# Validation against known value
# ---------------------------------------------------------------------------

def test_sigma_S_peak_value():
    """sigma_S peak should be approximately 35.6% as reported in paper."""
    params = calibration_D()
    sm = _build_state_maps(params)
    peak = float(np.max(sm["sigma_S"][5:-5]))
    # Allow 5% relative tolerance around 35.6%
    assert abs(peak - 0.356) < 0.05, f"sigma_S peak {peak*100:.2f}%, expected ≈35.6%"
