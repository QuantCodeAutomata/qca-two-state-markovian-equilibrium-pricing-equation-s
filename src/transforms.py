"""Transforms and closed-form utilities for the pricing model.

Converts between the transformed variable Phi = varphi^theta and the
pricing function varphi, and provides the exact affine solution at theta=1.
"""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from .params import ModelParams


# ---------------------------------------------------------------------------
# Closed-form solution (theta = 1)
# ---------------------------------------------------------------------------

def compute_affine_exact(params: ModelParams):
    """Exact affine closed-form solution varphi(p) = a + b*p at theta=1.

    Derived from the linear BVP:
        -alpha(p)*varphi'' - beta(p)*varphi' + c(p)*varphi = 1

    with singular-endpoint BCs:
        -lam21*varphi'(0) + c(0)*varphi(0) = 1
         lam12*varphi'(1) + c(1)*varphi(1) = 1

    Returns
    -------
    a, b : float
        Coefficients of the affine solution varphi(p) = a + b*p.
    """
    from .ode_functions import eta as eta_fn, c_p

    eta_val = eta_fn(params)
    c0 = c_p(np.array([0.0]), params)[0]
    c1 = c_p(np.array([1.0]), params)[0]
    lam12 = params.lam12
    lam21 = params.lam21

    denom = c0 * c1 + c0 * lam12 + c1 * lam21
    b = eta_val / denom
    a = (1.0 + lam21 * b) / c0
    return a, b


# ---------------------------------------------------------------------------
# Recovery from Phi
# ---------------------------------------------------------------------------

def recover_varphi(
    p_grid: np.ndarray,
    Phi: np.ndarray,
    dPhi: np.ndarray,
    theta: float,
    use_pchip: bool = False,
) -> dict:
    """Recover varphi and its derivatives from Phi = varphi^theta.

    Parameters
    ----------
    p_grid    : 1-D array of belief grid points in [0,1]
    Phi       : array of Phi values on p_grid
    dPhi      : array of Phi' values on p_grid (from BVP solver)
    theta     : EZ aggregator parameter
    use_pchip : if True, use PchipInterpolator instead of CubicSpline

    Returns
    -------
    dict with keys: varphi, dvarphi, ddvarphi, cs_varphi, cs_Phi
    """
    varphi = Phi ** (1.0 / theta)

    if use_pchip:
        cs_varphi = PchipInterpolator(p_grid, varphi)
    else:
        cs_varphi = CubicSpline(p_grid, varphi)

    dvarphi = cs_varphi(p_grid, 1)
    ddvarphi = cs_varphi(p_grid, 2)

    cs_Phi = CubicSpline(p_grid, Phi)

    return {
        "varphi": varphi,
        "dvarphi": dvarphi,
        "ddvarphi": ddvarphi,
        "cs_varphi": cs_varphi,
        "cs_Phi": cs_Phi,
    }


def compute_ell_and_derivatives(
    p_grid: np.ndarray,
    varphi: np.ndarray,
    cs_varphi,
) -> tuple:
    """Compute ell = log(varphi) and its spline derivatives.

    Returns
    -------
    ell, dell, ddell, cs_ell
    """
    ell = np.log(varphi)
    cs_ell = CubicSpline(p_grid, ell)
    dell = cs_ell(p_grid, 1)
    ddell = cs_ell(p_grid, 2)
    return ell, dell, ddell, cs_ell
