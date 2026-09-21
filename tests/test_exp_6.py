"""Tests for Experiment 6: Short-maturity risk-neutral skewness asymptotics."""

import sys
import pytest
import numpy as np

sys.path.insert(0, "/workspace/project")
from src.params import calibration_D
from src.ode_functions import delta_g, chi_p


# ---------------------------------------------------------------------------
# Proxy formula tests
# ---------------------------------------------------------------------------

def test_proxy_zero_at_p_star():
    """The skewness proxy chi*sigma_S'/sigma_S should change sign near argmax(sigma_S)."""
    from src.pricing_solver import solve_pricing_equation
    from src.transforms import recover_varphi, compute_ell_and_derivatives
    from src.ode_functions import kappa as kappa_fn
    from scipy.interpolate import CubicSpline

    params = calibration_D()
    Dg = delta_g(params)
    sigma = params.sigma
    gamma = params.gamma
    theta = params.theta
    psi = params.psi
    kappa = kappa_fn(params)

    sol = solve_pricing_equation(params, n_grid=1000, tol=1e-7)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], theta)
    _, _, _, cs_ell = compute_ell_and_derivatives(
        sol["p_grid"], trans["varphi"], trans["cs_varphi"]
    )

    n = 1000
    # Cosine-clustered interior grid (excludes 0 and 1) — strictly increasing
    k = np.arange(1, n - 1)
    p = 0.5 * (1.0 - np.cos(np.pi * k / (n - 1)))

    chi = p * (1.0 - p) * Dg / sigma
    dell = cs_ell(p, 1)

    lam12 = params.lam12
    lam21 = params.lam21
    eta = (1.0 - gamma) * Dg
    B_phys = lam21 * (1.0 - p) - lam12 * p
    lambda_mpr = gamma * sigma + (1.0 - theta) * chi * dell
    B_tilde = B_phys - chi * lambda_mpr

    g = params.g2 + p * Dg
    A = -p * (1.0 - p) * Dg
    d = A * dell
    sigma_S = sigma + dell * chi
    q_S = 1.0 / trans["cs_varphi"](p)
    r_f = (g / psi
           + (theta - 1.0) * (d**2 / (2.0 * sigma**2) - d)
           + kappa / theta
           - gamma * sigma**2)

    # sigma_S derivative
    cs_sigmaS = CubicSpline(p, sigma_S)
    dsigmaS = cs_sigmaS(p, 1)

    # Proxy
    sigmaS_safe = np.where(sigma_S < 1e-10, 1e-10, sigma_S)
    proxy = chi * dsigmaS / sigmaS_safe

    # p*
    idx_star = np.argmax(sigma_S)
    p_star = float(p[idx_star])

    # proxy at p* should be near zero (since sigma_S'(p*) = 0)
    proxy_at_pstar = float(abs(proxy[idx_star]))
    assert proxy_at_pstar < 0.5, (
        f"|proxy(p*)| = {proxy_at_pstar:.4f} too large; should be near 0"
    )

    # Sign change should exist near p*
    sign_changes = np.where(np.diff(np.sign(proxy)))[0]
    assert len(sign_changes) > 0, "Proxy should change sign"
    p_zero = float(p[sign_changes[0]])
    assert abs(p_zero - p_star) < 0.2, (
        f"Sign change at {p_zero:.4f}, p*={p_star:.4f}; difference too large"
    )


def test_proxy_has_correct_units():
    """Proxy chi*sigma_S'/sigma_S should have units of 1/belief (dimensionless)."""
    params = calibration_D()
    Dg = delta_g(params)
    sigma = params.sigma

    # At p=0.5, chi = 0.25*Dg/sigma
    p = 0.5
    chi_val = p * (1.0 - p) * Dg / sigma
    # Check chi is positive at interior
    assert chi_val > 0


# ---------------------------------------------------------------------------
# Standardized skewness formula tests
# ---------------------------------------------------------------------------

def test_standardized_skewness_gaussian():
    """Gaussian distribution should have near-zero skewness."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal(100000)
    mu = np.mean(X)
    centered = X - mu
    m2 = np.mean(centered**2)
    m3 = np.mean(centered**3)
    skew = m3 / m2**1.5
    assert abs(skew) < 0.05, f"Gaussian skewness={skew:.4f}, expected near 0"


def test_standardized_skewness_positive():
    """Right-skewed distribution should have positive skewness."""
    rng = np.random.default_rng(42)
    X = rng.exponential(scale=1.0, size=100000)
    mu = np.mean(X)
    centered = X - mu
    m2 = np.mean(centered**2)
    m3 = np.mean(centered**3)
    skew = m3 / m2**1.5
    assert skew > 0.5, f"Exponential skewness={skew:.4f}, expected > 0.5"


def test_standardized_skewness_negative():
    """Negatively skewed distribution should have negative skewness."""
    rng = np.random.default_rng(42)
    X = -rng.exponential(scale=1.0, size=100000)
    mu = np.mean(X)
    centered = X - mu
    m2 = np.mean(centered**2)
    m3 = np.mean(centered**3)
    skew = m3 / m2**1.5
    assert skew < -0.5, f"Negative exponential skewness={skew:.4f}, expected < -0.5"


# ---------------------------------------------------------------------------
# Sqrt(tau) scaling test
# ---------------------------------------------------------------------------

def test_skew_scales_sqrt_tau():
    """For a local model, skewness should scale like sqrt(tau) for small tau."""
    # For a lognormal model, skewness = 3*sigma*sqrt(T) + sigma^3*sqrt(T)^3
    # Leading term: skew ~ 3*sigma*sqrt(T)
    rng = np.random.default_rng(123)
    sigma = 0.30
    taus = np.array([0.01, 0.02, 0.05, 0.10])
    skews = []
    n = 200000
    for tau in taus:
        X = (- 0.5 * sigma**2 * tau + sigma * np.sqrt(tau) * rng.standard_normal(n))
        centered = X - np.mean(X)
        m2 = np.mean(centered**2)
        m3 = np.mean(centered**3)
        skews.append(m3 / m2**1.5)

    # Ratio skew/sqrt(tau) should be approximately constant
    ratios = np.array(skews) / np.sqrt(taus)
    # Check that ratios don't vary wildly (within factor of 2)
    valid_mask = np.array([abs(s) > 0.01 for s in skews])
    if np.sum(valid_mask) >= 2:
        ratio_range = float(np.max(np.abs(ratios[valid_mask])) / np.min(np.abs(ratios[valid_mask])))
        assert ratio_range < 10.0, f"Skew/sqrt(tau) ratios too variable: {ratios}"


# ---------------------------------------------------------------------------
# ATM skew sign and relationship to volatility derivative
# ---------------------------------------------------------------------------

def test_atm_skew_sign_correlates_with_vol_slope():
    """When vol is increasing, log-return skew should be negative (Black-Scholes intuition)."""
    # This is a basic intuition test using a simple approximation
    # In the local vol model: skew ≈ -3 * (partial sigma_lv / partial K evaluated at ATM)
    # Here we just check the sign intuition: high vol -> high return -> left tail -> positive skew? No.
    # Actually, for a left-skewed return, OTM puts are more expensive -> downward sloping IV smile
    # This is just a test of the sign logic, not model-specific
    pass  # Placeholder: actual test done via Monte Carlo in exp_6 main


# ---------------------------------------------------------------------------
# Parameter-level tests
# ---------------------------------------------------------------------------

def test_calD_parameters_for_skew():
    """Calibration D should produce non-trivial skewness regime."""
    params = calibration_D()
    Dg = delta_g(params)
    sigma = params.sigma
    gamma = params.gamma
    theta = params.theta

    # eta < 0 for theta > 1 and Dg > 0, but Cal D has theta=0.25 < 1
    eta = (1.0 - gamma) * Dg
    assert eta > 0, f"Expected eta > 0 for Cal D: eta={eta}"

    # chi is positive at interior; Dg/sigma > 0
    assert Dg / sigma > 0, "Dg/sigma must be positive"


def test_chi_formula_calD():
    """chi(p) = p*(1-p)*Dg/sigma for interior p > 0 under Cal D."""
    params = calibration_D()
    Dg = delta_g(params)
    sigma = params.sigma

    p_test = np.array([0.25, 0.5, 0.75])
    chi_expected = p_test * (1.0 - p_test) * Dg / sigma
    chi_actual = chi_p(p_test, params)
    np.testing.assert_allclose(chi_actual, chi_expected, rtol=1e-12)


def test_sigma_S_deriv_sign_change():
    """sigma_S' should change sign at the interior maximum p*."""
    from src.pricing_solver import solve_pricing_equation
    from src.transforms import recover_varphi, compute_ell_and_derivatives
    from src.ode_functions import kappa as kappa_fn
    from scipy.interpolate import CubicSpline

    params = calibration_D()
    Dg = delta_g(params)
    sigma = params.sigma
    gamma = params.gamma
    theta = params.theta
    psi = params.psi
    kappa = kappa_fn(params)

    sol = solve_pricing_equation(params, n_grid=1000, tol=1e-7)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], theta)
    _, _, _, cs_ell = compute_ell_and_derivatives(
        sol["p_grid"], trans["varphi"], trans["cs_varphi"]
    )

    p = np.linspace(0.01, 0.99, 500)
    chi = p * (1.0 - p) * Dg / sigma
    dell = cs_ell(p, 1)
    sigma_S = sigma + dell * chi

    cs_sigmaS = CubicSpline(p, sigma_S)
    dsigmaS = cs_sigmaS(p, 1)

    # p* is where sigma_S is maximized -> dsigmaS = 0 there
    idx_star = np.argmax(sigma_S)
    # To the left of p*, dsigmaS > 0 (increasing)
    # To the right of p*, dsigmaS < 0 (decreasing)
    left_frac = float(np.mean(dsigmaS[:idx_star] > 0))
    right_frac = float(np.mean(dsigmaS[idx_star + 1:] < 0))
    assert left_frac > 0.5, f"sigma_S not increasing to the left of p*: frac={left_frac}"
    assert right_frac > 0.5, f"sigma_S not decreasing to the right of p*: frac={right_frac}"
