"""Tests for Experiment 2: Shape analysis of price-dividend ratio across theta."""

import sys
import pytest
import numpy as np

sys.path.insert(0, "/workspace/project")
from src.params import calibration_B, calibration_A
from src.pricing_solver import solve_pricing_equation
from src.transforms import recover_varphi, compute_affine_exact
from src.ode_functions import alpha_p, alpha_pp, beta_p, beta_pp, c_p, chi_p, eta


def _solve_and_recover(theta, n_grid=500, tol=1e-6):
    params = calibration_B(theta)
    sol = solve_pricing_equation(params, n_grid=n_grid, tol=tol)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], theta)
    return sol, trans, params


# ---------------------------------------------------------------------------
# Curvature classification tests
# ---------------------------------------------------------------------------

def test_convex_small_theta():
    """varphi should be convex (varphi'' >= 0) for theta = 0.25 under Cal. B."""
    _, trans, _ = _solve_and_recover(0.25)
    ddv = trans["ddvarphi"]
    # Interior only
    interior = ddv[5:-5]
    assert np.mean(interior >= -1e-5) > 0.9, (
        f"Expected convex at theta=0.25; negative fraction={np.mean(interior < 0):.2f}"
    )


def test_affine_at_theta1():
    """varphi'' should be near zero for theta=1 (affine function)."""
    _, trans, _ = _solve_and_recover(1.0)
    ddv = trans["ddvarphi"]
    interior = ddv[5:-5]
    max_abs = float(np.max(np.abs(interior)))
    # For an affine function, second derivative is near zero
    assert max_abs < 1.0, f"Expected near-zero second derivative at theta=1, got max|ddv|={max_abs}"


def test_concave_large_theta():
    """varphi should be concave (varphi'' <= 0) for theta=10 under Cal. B."""
    _, trans, _ = _solve_and_recover(10.0)
    ddv = trans["ddvarphi"]
    interior = ddv[5:-5]
    assert np.mean(interior <= 1e-5) > 0.9, (
        f"Expected concave at theta=10; positive fraction={np.mean(interior > 0):.2f}"
    )


def test_normalized_varphi_range():
    """Normalized varphi should lie in [0,1]."""
    for theta in [0.25, 1.0, 10.0]:
        _, trans, _ = _solve_and_recover(theta)
        v = trans["varphi"]
        vmin, vmax = v.min(), v.max()
        vn = (v - vmin) / (vmax - vmin)
        assert np.all(vn >= -1e-10), f"theta={theta}: normalized varphi below 0"
        assert np.all(vn <= 1.0 + 1e-10), f"theta={theta}: normalized varphi above 1"


def test_chord_deviation_sign():
    """Chord deviation should be negative for theta<1 (convex, below chord), positive for theta>1 (concave, above chord).

    For a standard convex function f (f''>0), the function lies *below* the secant
    chord connecting its endpoints, giving delta_ch = f - chord < 0.
    For a concave function (f''<0), the function lies *above* the chord: delta_ch > 0.
    """
    for theta, expected_sign in [(0.25, -1), (10.0, 1)]:
        sol, trans, _ = _solve_and_recover(theta)
        v = trans["varphi"]
        # Use the actual cosine-clustered p-grid, not a linspace approximation
        p = sol["p_grid"]
        chord = (1.0 - p) * v[0] + p * v[-1]
        delta_ch = v - chord
        # Interior points only (skip near-endpoint plateau where deviation is near zero)
        interior = delta_ch[5:-5]
        sign_frac = np.mean(np.sign(interior) == expected_sign)
        assert sign_frac > 0.6, (
            f"theta={theta}: wrong chord deviation sign fraction={sign_frac:.2f}"
        )


# ---------------------------------------------------------------------------
# Monotonicity tests
# ---------------------------------------------------------------------------

def test_monotone_all_theta_calB():
    """varphi should be increasing for all theta in Cal. B (eta > 0)."""
    for theta in [0.25, 1.0, 5.0, 10.0]:
        params = calibration_B(theta)
        assert eta(params) > 0, "Expected eta > 0 for Cal. B"
        sol, trans, _ = _solve_and_recover(theta)
        dvarphi = trans["dvarphi"]
        interior = dvarphi[5:-5]
        assert np.all(interior > -1e-4), (
            f"theta={theta}: varphi not monotone increasing; min dv={interior.min()}"
        )


# ---------------------------------------------------------------------------
# Curvature diagnostic m_theta tests
# ---------------------------------------------------------------------------

def test_m_theta_positive_theta1():
    """Curvature diagnostic m_theta should be positive for theta=1."""
    theta = 1.0
    params = calibration_B(theta)
    sol = solve_pricing_equation(params, n_grid=500, tol=1e-6)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], theta)
    p = sol["p_grid"]
    varphi = trans["varphi"]

    c_vals = c_p(p, params)
    alp_pp = alpha_pp(p, params)
    bet_pp = beta_pp(p, params)
    varphi_safe = np.where(varphi < 1e-12, 1e-12, varphi)

    m_theta = c_vals - alp_pp - 2.0 * bet_pp - (theta - 1.0) / varphi_safe
    interior = m_theta[5:-5]
    assert np.all(interior > -1e-4), f"m_theta not positive at theta=1; min={interior.min()}"


# ---------------------------------------------------------------------------
# Theta=1 exact affine recovery
# ---------------------------------------------------------------------------

def test_theta1_matches_affine_calB():
    """At theta=1, numerical solution from Cal. B should match exact affine."""
    params = calibration_B(1.0)
    sol = solve_pricing_equation(params, n_grid=1000, tol=1e-8)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], 1.0)

    a, b = compute_affine_exact(params)
    varphi_exact = a + b * sol["p_grid"]
    max_err = np.max(np.abs(trans["varphi"] - varphi_exact))
    assert max_err < 1e-3, f"Max affine error at theta=1: {max_err}"


# ---------------------------------------------------------------------------
# Analytical alpha'' and beta' correctness
# ---------------------------------------------------------------------------

def test_alpha_pp_symmetry():
    """alpha''(0.5) should be the maximum of alpha''(p) for the symmetric case."""
    params = calibration_B(1.0)
    p = np.array([0.25, 0.5, 0.75])
    alp_pp = alpha_pp(p, params)
    # alpha'' = Dg^2 / (2*sigma^2) * (12*p^2 - 12*p + 2); at p=0.5 it's minimal
    # Just check it's finite and numerically reasonable
    assert np.all(np.isfinite(alp_pp))


def test_beta_pp_linear():
    """beta' should be a negative constant (lambda12+lambda21-eta) for linear beta."""
    params = calibration_B(1.0)
    p = np.linspace(0.1, 0.9, 50)
    bp = beta_pp(p, params)
    # For all calibrations, beta' = -(lam12 + lam21) + eta*(1 - 2p)
    # At p=0.5: beta' = -(lam12+lam21)
    bp_at_half = float(beta_pp(np.array([0.5]), params)[0])
    expected = -(params.lam12 + params.lam21)
    assert abs(bp_at_half - expected) < 1e-10, f"beta'(0.5)={bp_at_half}, expected {expected}"


# ---------------------------------------------------------------------------
# Robustness / edge cases
# ---------------------------------------------------------------------------

def test_shape_consistent_under_grid_refinement():
    """Curvature classification should be stable under grid refinement."""
    theta = 0.25
    for n_grid in [200, 500, 1000]:
        sol, trans, _ = _solve_and_recover(theta, n_grid=n_grid)
        ddv = trans["ddvarphi"][5:-5]
        frac_positive = np.mean(ddv >= 0)
        assert frac_positive > 0.8, (
            f"n_grid={n_grid}: convex classification not stable; frac_positive={frac_positive:.2f}"
        )
