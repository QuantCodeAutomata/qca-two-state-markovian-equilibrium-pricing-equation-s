"""Diagnostic utilities for validating BVP solutions.

All functions accept a sol_dict returned by solve_pricing_equation,
plus the ModelParams, and return structured diagnostics.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from .params import ModelParams
from .ode_functions import alpha_p, alpha_pp, beta_p, beta_pp, c_p, kappa


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def compute_ode_residual(
    p_eval: np.ndarray,
    sol_dict: dict,
    params: ModelParams,
) -> np.ndarray:
    """Evaluate the interior ODE residual on p_eval.

    res(p) = -alpha(p)*Phi''(p) - beta(p)*Phi'(p) + c(p)*Phi(p) - theta*Phi(p)^q

    Phi'' is obtained from a CubicSpline of the grid solution.

    Returns
    -------
    res : np.ndarray, shape (len(p_eval),) — absolute residual; should be near zero
    """
    theta = params.theta
    q = 1.0 - 1.0 / theta

    p_grid = sol_dict["p_grid"]
    Phi_grid = sol_dict["Phi"]

    cs_Phi = CubicSpline(p_grid, Phi_grid)

    Phi = cs_Phi(p_eval)
    ddPhi = cs_Phi(p_eval, 2)

    # Evaluate coefficients
    alpha = alpha_p(p_eval, params)
    beta = beta_p(p_eval, params)
    c = c_p(p_eval, params)

    Phi_safe = np.where(Phi < 1e-12, 1e-12, Phi)
    res = -alpha * ddPhi - beta * cs_Phi(p_eval, 1) + c * Phi_safe - theta * Phi_safe ** q
    return res


def compute_ode_relative_residual(
    p_eval: np.ndarray,
    sol_dict: dict,
    params: ModelParams,
) -> np.ndarray:
    """Evaluate the relative ODE residual: abs(res(p)) / Phi(p).

    Useful for large-theta cases where Phi is numerically large.
    """
    p_grid = sol_dict["p_grid"]
    cs_Phi = CubicSpline(p_grid, sol_dict["Phi"])
    Phi = cs_Phi(p_eval)
    Phi_safe = np.where(Phi < 1e-12, 1e-12, Phi)
    res = compute_ode_residual(p_eval, sol_dict, params)
    return np.abs(res) / Phi_safe


def compute_bc_residuals(sol_dict: dict, params: ModelParams) -> dict:
    """Evaluate boundary condition residuals.

    Returns
    -------
    dict with keys 'res_left' and 'res_right'
    """
    theta = params.theta
    q = 1.0 - 1.0 / theta

    p_grid = sol_dict["p_grid"]
    Phi_grid = sol_dict["Phi"]
    cs_Phi = CubicSpline(p_grid, Phi_grid)

    c0 = c_p(np.array([0.0]), params)[0]
    c1 = c_p(np.array([1.0]), params)[0]

    Phi0 = cs_Phi(0.0)
    dPhi0 = cs_Phi(0.0, 1)
    Phi1 = cs_Phi(1.0)
    dPhi1 = cs_Phi(1.0, 1)

    Phi0_safe = max(Phi0, 1e-12)
    Phi1_safe = max(Phi1, 1e-12)

    res_left = -params.lam21 * dPhi0 + c0 * Phi0_safe - theta * Phi0_safe ** q
    res_right = params.lam12 * dPhi1 + c1 * Phi1_safe - theta * Phi1_safe ** q

    return {"res_left": float(res_left), "res_right": float(res_right)}


def check_positivity(sol_dict: dict) -> dict:
    """Assert Phi > 0 and varphi > 0 everywhere on the grid.

    Returns
    -------
    dict with keys 'Phi_min', 'varphi_min', 'ok'
    """
    Phi = sol_dict["Phi"]
    params = sol_dict["params"]
    theta = params.theta

    varphi = Phi ** (1.0 / theta)

    Phi_min = float(np.min(Phi))
    varphi_min = float(np.min(varphi))
    ok = bool(Phi_min > 0 and varphi_min > 0)

    assert ok, f"Positivity violated: Phi_min={Phi_min:.4g}, varphi_min={varphi_min:.4g}"
    return {"Phi_min": Phi_min, "varphi_min": varphi_min, "ok": ok}


def check_bounds(sol_dict: dict, params: ModelParams) -> dict:
    """Check theoretical bounds: (theta/c_plus)^theta <= Phi <= (theta/c_minus)^theta.

    c_plus  = max_p c(p)  (upper envelope of c)
    c_minus = min_p c(p)  (lower envelope of c)

    The bounds are only valid when c_minus > 0 (full admissibility).  If c takes
    non-positive values the bound fields are returned as None with applicable=False.

    Returns
    -------
    dict with keys 'lb', 'ub', 'Phi_min', 'Phi_max', 'lb_ok', 'ub_ok', 'applicable'
    """
    theta = params.theta
    p_grid = sol_dict["p_grid"]
    Phi = sol_dict["Phi"]

    c_vals = c_p(p_grid, params)
    c_plus = float(np.max(c_vals))
    c_minus = float(np.min(c_vals))

    Phi_min = float(np.min(Phi))
    Phi_max = float(np.max(Phi))

    if c_minus <= 0 or c_plus <= 0:
        return {
            "lb": None,
            "ub": None,
            "Phi_min": Phi_min,
            "Phi_max": Phi_max,
            "lb_ok": None,
            "ub_ok": None,
            "applicable": False,
            "c_min": c_minus,
            "c_max": c_plus,
        }

    lb = float((theta / c_plus) ** theta)
    ub = float((theta / c_minus) ** theta)

    lb_ok = bool(Phi_min >= lb * (1.0 - 1e-4))
    ub_ok = bool(Phi_max <= ub * (1.0 + 1e-4))

    return {
        "lb": lb,
        "ub": ub,
        "Phi_min": Phi_min,
        "Phi_max": Phi_max,
        "lb_ok": lb_ok,
        "ub_ok": ub_ok,
        "applicable": True,
        "c_min": c_minus,
        "c_max": c_plus,
    }


def check_monotonicity(dvarphi: np.ndarray, params: ModelParams) -> dict:
    """Verify sign of dvarphi is consistent with sign of eta.

    eta = (1-gamma)*Delta_g. If eta > 0 then varphi should be increasing.

    Returns
    -------
    dict with keys 'eta', 'expected_sign', 'actual_sign', 'ok'
    """
    from .ode_functions import eta as eta_fn

    eta_val = eta_fn(params)
    expected_sign = int(np.sign(eta_val))

    if expected_sign > 0:
        ok = bool(np.all(dvarphi >= -1e-8))
        actual_sign = 1
    elif expected_sign < 0:
        ok = bool(np.all(dvarphi <= 1e-8))
        actual_sign = -1
    else:
        ok = True
        actual_sign = 0

    return {
        "eta": float(eta_val),
        "expected_sign": expected_sign,
        "actual_sign": actual_sign,
        "ok": ok,
    }


# ---------------------------------------------------------------------------
# Full summary
# ---------------------------------------------------------------------------

def compute_residuals_summary(
    sol_dict: dict,
    transform_dict: dict,
    params: ModelParams,
) -> dict:
    """Compute a comprehensive diagnostic summary.

    Parameters
    ----------
    sol_dict       : output of solve_pricing_equation
    transform_dict : output of recover_varphi
    params         : ModelParams

    Returns
    -------
    Nested dict with keys: 'ode_residual', 'bc_residuals', 'positivity',
                           'bounds', 'monotonicity', 'success'

    Note: ``success`` reflects scipy's internal convergence flag.  For this
    class of singular BVPs it may be False even when the solution is accurate;
    always validate via the ``ode_residual`` fields.
    """
    p_grid = sol_dict["p_grid"]

    # Interior residuals (avoid singular endpoints)
    p_interior = p_grid[(p_grid > 0.01) & (p_grid < 0.99)]
    ode_res = compute_ode_residual(p_interior, sol_dict, params)
    ode_rel = compute_ode_relative_residual(p_interior, sol_dict, params)

    ode_sup = float(np.max(np.abs(ode_res)))
    ode_rel_sup = float(np.max(ode_rel))

    bc_res = compute_bc_residuals(sol_dict, params)
    pos = check_positivity(sol_dict)
    bounds = check_bounds(sol_dict, params)
    mono = check_monotonicity(transform_dict["dvarphi"], params)

    return {
        "ode_residual": {
            "sup_norm": ode_sup,
            "rms": float(np.sqrt(np.mean(ode_res ** 2))),
            "relative_sup": ode_rel_sup,
        },
        "bc_residuals": bc_res,
        "positivity": pos,
        "bounds": bounds,
        "monotonicity": mono,
        "success": sol_dict["success"],
    }
