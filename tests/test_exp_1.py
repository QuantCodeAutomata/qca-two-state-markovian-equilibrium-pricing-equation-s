"""Tests for Experiment 1: Two-state Markovian pricing equation solver and validation."""

import sys
import pytest
import numpy as np

sys.path.insert(0, "/workspace/project")
from src.params import calibration_A, calibration_B, calibration_C, calibration_D, ModelParams
from src.ode_functions import delta_g, eta, kappa, alpha_p, alpha_pp, beta_p, beta_pp, c_p, chi_p
from src.pricing_solver import solve_pricing_equation, make_rhs, make_bc
from src.transforms import compute_affine_exact, recover_varphi
from src.diagnostics import (
    compute_bc_residuals, check_positivity, check_bounds, check_monotonicity
)


# ---------------------------------------------------------------------------
# Parameter admissibility tests
# ---------------------------------------------------------------------------

def test_calibration_A_admissibility():
    """Calibration A parameters should satisfy all admissibility conditions."""
    params = calibration_A()
    p_grid = np.linspace(0, 1, 200)
    assert delta_g(params) > 0, "Delta_g must be positive"
    assert params.lam12 > 0 and params.lam21 > 0
    c_vals = c_p(p_grid, params)
    assert np.min(c_vals) > 0, f"c(p) min={np.min(c_vals)}"


def test_calibration_B_admissibility():
    """Calibration B parameters should pass admissibility for theta in {0.25, 1, 10}."""
    p_grid = np.linspace(0, 1, 200)
    for theta in [0.25, 1.0, 10.0]:
        params = calibration_B(theta)
        assert delta_g(params) > 0
        c_vals = c_p(p_grid, params)
        assert np.min(c_vals) > 0, f"theta={theta}: min c(p)={np.min(c_vals)}"


def test_calibration_D_min_c():
    """Calibration D should have min c(p) ≈ 0.005128."""
    params = calibration_D()
    p_grid = np.linspace(0, 1, 1000)
    c_vals = c_p(p_grid, params)
    assert abs(np.min(c_vals) - 0.005128) < 0.0001, f"min c(p)={np.min(c_vals)}"


def test_delta_g_positive():
    """Delta_g must be positive for all standard calibrations."""
    for cal in [calibration_A(), calibration_B(1.0), calibration_C(1.0), calibration_D()]:
        assert delta_g(cal) > 0


# ---------------------------------------------------------------------------
# Exact affine solution tests (theta=1)
# ---------------------------------------------------------------------------

def test_affine_solution_theta1():
    """Affine solution a + b*p at theta=1 should be positive for calibration A."""
    params = calibration_A()
    a, b = compute_affine_exact(params)
    p_test = np.linspace(0, 1, 100)
    varphi_exact = a + b * p_test
    assert np.all(varphi_exact > 0), "Affine solution must be positive"
    assert b > 0, "Slope b must be positive when eta > 0"


def test_affine_bc_satisfaction():
    """Affine solution must satisfy both boundary conditions at theta=1."""
    params = calibration_A()
    a, b = compute_affine_exact(params)
    c0 = c_p(np.array([0.0]), params)[0]
    c1 = c_p(np.array([1.0]), params)[0]
    lam12 = params.lam12
    lam21 = params.lam21

    # BC at p=0: -lam21*b + c0*a = 1
    bc0_res = -lam21 * b + c0 * a - 1.0
    # BC at p=1: lam12*b + c1*(a+b) = 1
    bc1_res = lam12 * b + c1 * (a + b) - 1.0

    assert abs(bc0_res) < 1e-10, f"BC at p=0 residual={bc0_res}"
    assert abs(bc1_res) < 1e-10, f"BC at p=1 residual={bc1_res}"


def test_affine_ode_satisfaction():
    """Affine solution must satisfy the ODE at theta=1 (alpha*phi''=0 exactly)."""
    params = calibration_A()
    a, b = compute_affine_exact(params)
    # phi'' = 0 for affine => ODE reduces to: -beta*b + c*(a+b*p) = 1
    p_test = np.linspace(0.05, 0.95, 50)
    beta = beta_p(p_test, params)
    c = c_p(p_test, params)
    varphi = a + b * p_test
    # ODE: -alpha*0 - beta*b + c*varphi = 1
    residual = -beta * b + c * varphi - 1.0
    assert np.max(np.abs(residual)) < 1e-10, f"Max ODE residual={np.max(np.abs(residual))}"


# ---------------------------------------------------------------------------
# Numerical solver tests
# ---------------------------------------------------------------------------

def test_solver_positive_solution_calA():
    """Solver must produce positive Phi for Calibration A."""
    params = calibration_A()
    sol = solve_pricing_equation(params, n_grid=500, tol=1e-6)
    assert np.all(sol["Phi"] > 0), "Phi must be positive"


def test_solver_affine_benchmark_calA():
    """At theta=1, numerical solution should match exact affine to within 1e-4."""
    params = calibration_A()
    sol = solve_pricing_equation(params, n_grid=1000, tol=1e-8)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta)
    varphi_num = trans["varphi"]

    a, b = compute_affine_exact(params)
    varphi_exact = a + b * sol["p_grid"]
    max_err = np.max(np.abs(varphi_num - varphi_exact))
    assert max_err < 1e-4, f"Max error vs affine: {max_err}"


def test_solver_positivity_calB():
    """Solver should produce positive solutions for Calibration B at all theta."""
    for theta in [0.25, 1.0, 10.0]:
        params = calibration_B(theta)
        sol = solve_pricing_equation(params, n_grid=500, tol=1e-6)
        assert np.all(sol["Phi"] > 0), f"theta={theta}: Phi not positive"
        trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], theta)
        assert np.all(trans["varphi"] > 0), f"theta={theta}: varphi not positive"


def test_solver_monotonicity():
    """varphi should be increasing when eta > 0 (calibrations A, B, C, D)."""
    for cal_fn, theta in [(calibration_A, 1.0), (calibration_B, 1.0)]:
        params = cal_fn() if cal_fn == calibration_A else cal_fn(theta)
        assert eta(params) > 0, "eta must be positive for this test"
        sol = solve_pricing_equation(params, n_grid=500, tol=1e-6)
        trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta)
        dvarphi = trans["dvarphi"]
        # Allow small tolerance at endpoints
        interior = dvarphi[5:-5]
        assert np.all(interior > -1e-6), f"varphi not monotone increasing: min dv={interior.min()}"


# ---------------------------------------------------------------------------
# ODE function tests
# ---------------------------------------------------------------------------

def test_alpha_nonneg():
    """alpha(p) must be non-negative on [0,1]."""
    params = calibration_A()
    p = np.linspace(0, 1, 100)
    assert np.all(alpha_p(p, params) >= 0)


def test_alpha_zero_at_boundary():
    """alpha(0) = alpha(1) = 0 (degenerate diffusion at endpoints)."""
    params = calibration_A()
    assert abs(alpha_p(np.array([0.0]), params)[0]) < 1e-14
    assert abs(alpha_p(np.array([1.0]), params)[0]) < 1e-14


def test_chi_zero_at_boundary():
    """chi(0) = chi(1) = 0 (belief diffusion vanishes at boundaries)."""
    params = calibration_A()
    assert abs(chi_p(np.array([0.0]), params)[0]) < 1e-14
    assert abs(chi_p(np.array([1.0]), params)[0]) < 1e-14


def test_alpha_pp_formula():
    """Analytical alpha'' should match numerical second derivative."""
    params = calibration_B(2.0)
    p_test = np.array([0.25, 0.5, 0.75])
    anal = alpha_pp(p_test, params)

    # Numerical second derivative
    dp = 1e-5
    alpha_m = alpha_p(p_test - dp, params)
    alpha_c = alpha_p(p_test, params)
    alpha_p2 = alpha_p(p_test + dp, params)
    num = (alpha_m - 2 * alpha_c + alpha_p2) / dp**2
    np.testing.assert_allclose(anal, num, rtol=1e-4)


def test_beta_pp_formula():
    """Analytical beta' should match numerical first derivative."""
    params = calibration_A()
    p_test = np.array([0.3, 0.5, 0.7])
    anal = beta_pp(p_test, params)

    dp = 1e-5
    beta_m = beta_p(p_test - dp, params)
    beta_p2 = beta_p(p_test + dp, params)
    num = (beta_p2 - beta_m) / (2 * dp)
    np.testing.assert_allclose(anal, num, rtol=1e-4)


# ---------------------------------------------------------------------------
# Boundary condition and residual tests
# ---------------------------------------------------------------------------

def test_bc_residuals_small_calA():
    """Boundary condition residuals should be small (< 1e-4) for Calibration A."""
    params = calibration_A()
    sol = solve_pricing_equation(params, n_grid=1000, tol=1e-8)
    bc_res = compute_bc_residuals(sol, params)
    assert abs(bc_res["res_left"]) < 1e-4, f"BC left residual too large: {bc_res['res_left']}"
    assert abs(bc_res["res_right"]) < 1e-4, f"BC right residual too large: {bc_res['res_right']}"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

def test_edge_theta_small():
    """Solver should handle small theta (theta=0.25) without NaN."""
    params = calibration_B(0.25)
    sol = solve_pricing_equation(params, n_grid=500, tol=1e-6)
    assert not np.any(np.isnan(sol["Phi"])), "NaN in Phi for theta=0.25"
    assert np.all(sol["Phi"] > 0)


def test_edge_theta_large():
    """Solver should handle large theta (theta=10) without NaN."""
    params = calibration_B(10.0)
    sol = solve_pricing_equation(params, n_grid=500, tol=1e-6)
    assert not np.any(np.isnan(sol["Phi"])), "NaN in Phi for theta=10"
    assert np.all(sol["Phi"] > 0)


def test_varphi_bounds():
    """varphi(p) must satisfy theoretical bounds theta/c_plus <= varphi <= theta/c_minus."""
    params = calibration_B(2.0)
    p_grid = np.linspace(0, 1, 200)
    c_vals = c_p(p_grid, params)
    c_plus = np.max(c_vals)
    c_minus = np.min(c_vals)
    theta = params.theta

    sol = solve_pricing_equation(params, n_grid=500, tol=1e-6)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], theta)
    varphi = trans["varphi"]

    lb = theta / c_plus
    ub = theta / c_minus
    assert np.all(varphi >= lb - 0.01), f"varphi below lower bound lb={lb}"
    assert np.all(varphi <= ub + 0.01), f"varphi above upper bound ub={ub}"


# ---------------------------------------------------------------------------
# Diagnostic module tests
# ---------------------------------------------------------------------------

def test_check_positivity_passes():
    """check_positivity should not raise for a valid solution."""
    params = calibration_A()
    sol = solve_pricing_equation(params, n_grid=500, tol=1e-6)
    # Should not raise
    result = check_positivity(sol)
    assert result["ok"] is True
    assert result["Phi_min"] > 0


def test_check_monotonicity_direction():
    """check_monotonicity should confirm increasing varphi when eta > 0."""
    params = calibration_A()
    sol = solve_pricing_equation(params, n_grid=500, tol=1e-6)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta)
    eta_val = eta(params)
    result = check_monotonicity(trans["dvarphi"], params)
    assert result["ok"], (
        f"Monotonicity inconsistency: eta={eta_val}, result={result}"
    )
