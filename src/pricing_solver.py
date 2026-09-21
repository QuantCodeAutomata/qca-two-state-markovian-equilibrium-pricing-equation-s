"""BVP solver for the two-state Markovian pricing equation.

Solves for Phi = varphi^theta on p in [0, 1] via scipy.integrate.solve_bvp.

The transformed ODE is:
    -alpha(p) * Phi''(p) - beta(p) * Phi'(p) + c(p) * Phi(p) = theta * Phi(p)^q,
    q = 1 - 1/theta

with singular-endpoint boundary conditions:
    p = 0: -lam21 * Phi'(0) + c(0) * Phi(0) - theta * Phi(0)^q = 0
    p = 1:  lam12 * Phi'(1) + c(1) * Phi(1) - theta * Phi(1)^q = 0
"""

import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicSpline
from .params import ModelParams
from .ode_functions import alpha_p, beta_p, c_p


def make_rhs(params: ModelParams):
    """Return the solve_bvp RHS function for state vector y = [Phi, Phi'].

    The ODE rearranged as a first-order system:
        dy[0]/dp = y[1]
        dy[1]/dp = (-beta * y[1] + c * y[0] - theta * y[0]^q) / alpha

    A tiny floor on alpha prevents division by zero at the singular endpoints;
    solve_bvp handles endpoints via the boundary conditions.
    """
    theta = params.theta
    q = 1.0 - 1.0 / theta
    eps = 1e-12

    def fun(p: np.ndarray, y: np.ndarray) -> np.ndarray:
        Phi = y[0]
        dPhi = y[1]

        alpha = alpha_p(p, params)
        beta = beta_p(p, params)
        c = c_p(p, params)

        alpha_safe = np.where(np.abs(alpha) < eps, eps, alpha)
        Phi_safe = np.where(Phi < eps, eps, Phi)

        ddPhi = (-beta * dPhi + c * Phi_safe - theta * Phi_safe ** q) / alpha_safe
        return np.vstack([dPhi, ddPhi])

    return fun


def make_bc(params: ModelParams):
    """Return the solve_bvp boundary-condition function.

    Residuals at p=0 and p=1 encode the regularity conditions at the
    singular endpoints of the ODE.
    """
    theta = params.theta
    q = 1.0 - 1.0 / theta
    c0 = c_p(np.array([0.0]), params)[0]
    c1 = c_p(np.array([1.0]), params)[0]
    lam12 = params.lam12
    lam21 = params.lam21
    eps = 1e-12

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        Phi0 = max(ya[0], eps)
        dPhi0 = ya[1]
        Phi1 = max(yb[0], eps)
        dPhi1 = yb[1]

        res0 = -lam21 * dPhi0 + c0 * Phi0 - theta * Phi0 ** q
        res1 = lam12 * dPhi1 + c1 * Phi1 - theta * Phi1 ** q
        return np.array([res0, res1])

    return bc


def initial_guess(p_grid: np.ndarray, params: ModelParams) -> np.ndarray:
    """Construct an initial guess for Phi by raising the affine theta=1 solution to theta.

    The theta=1 affine solution varphi_0(p) = a + b*p is exact for the EUT case.
    For general theta, Phi_0 = varphi_0^theta is a well-scaled starting point because
    varphi changes modestly with theta while Phi = varphi^theta has the right magnitude.
    A flat dPhi initialisation is used; solve_bvp refines the slope quickly.
    """
    from .transforms import compute_affine_exact

    theta = params.theta
    a, b = compute_affine_exact(params)
    varphi0 = a + b * p_grid
    # Guard against non-positive values (should not occur for admissible params)
    varphi0 = np.where(varphi0 < 1e-8, 1e-8, varphi0)
    Phi = varphi0 ** theta
    # Analytical derivative: d/dp [varphi0^theta] = theta * varphi0^(theta-1) * b
    dPhi = theta * varphi0 ** (theta - 1.0) * b
    return np.vstack([Phi, dPhi])


def _constant_guess(p_grid: np.ndarray, params: ModelParams) -> np.ndarray:
    """Flat initial guess: Phi = (theta/c_mean)^theta, dPhi = 0.

    Useful as a fallback when the affine-based guess leads to divergence.
    """
    theta = params.theta
    c = c_p(p_grid, params)
    c_mean = float(np.mean(c))
    Phi_const = (theta / c_mean) ** theta
    Phi = np.full_like(p_grid, Phi_const)
    dPhi = np.zeros_like(p_grid)
    return np.vstack([Phi, dPhi])


def solve_pricing_equation(
    params: ModelParams,
    n_grid: int = 2000,
    tol: float = 1e-8,
    max_nodes: int = 100_000,
) -> dict:
    """Solve the transformed pricing BVP for Phi = varphi^theta.

    Parameters
    ----------
    params    : ModelParams instance
    n_grid    : initial number of grid points (cosine-clustered at endpoints)
    tol       : solve_bvp tolerance
    max_nodes : maximum number of adaptive mesh nodes

    Returns
    -------
    dict with keys:
      p_grid   : 1-D array, initial evaluation grid
      Phi      : Phi values on p_grid
      dPhi     : Phi' values on p_grid
      sol      : raw solve_bvp OdeSolution object
      params   : the ModelParams used
      success  : bool
      residual : RMS residuals from solve_bvp (if available)
    """
    # Cosine-spaced grid for endpoint clustering
    i = np.arange(n_grid)
    p_grid = 0.5 * (1.0 - np.cos(np.pi * i / (n_grid - 1)))

    fun = make_rhs(params)
    bc = make_bc(params)

    # Primary guess: affine-based (well-scaled for all theta)
    y_init = initial_guess(p_grid, params)
    sol = solve_bvp(fun, bc, p_grid, y_init, tol=tol, max_nodes=max_nodes, verbose=0)

    # For singular BVPs (alpha=0 at both endpoints), scipy may return success=False
    # even when the solution is accurate.  We therefore validate by checking positivity
    # of the recovered Phi, and fall back to the constant guess only if needed.
    y_probe = sol.sol(p_grid)
    if np.any(y_probe[0] <= 0):
        # Primary guess produced non-physical values; try constant fallback
        y_init2 = _constant_guess(p_grid, params)
        sol2 = solve_bvp(fun, bc, p_grid, y_init2, tol=tol, max_nodes=max_nodes, verbose=0)
        if np.all(sol2.sol(p_grid)[0] > 0):
            sol = sol2

    # Evaluate on original grid via the continuous ODE solution
    y_eval = sol.sol(p_grid)
    Phi = y_eval[0]
    dPhi = y_eval[1]

    if np.any(Phi <= 0):
        raise ValueError(
            f"Non-positive Phi encountered (min={Phi.min():.4g}). "
            "Check parameter admissibility."
        )

    return {
        "p_grid": p_grid,
        "Phi": Phi,
        "dPhi": dPhi,
        "sol": sol,
        "params": params,
        "success": sol.success,
        "residual": getattr(sol, "rms_residuals", None),
    }
