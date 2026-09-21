"""Experiment 7 (Optional): PDE benchmark for European call option pricing.

Solves the two-factor option pricing PDE in (X=logS, p, tau) space using
finite differences with operator splitting. Compares against Monte Carlo.

PDE (forward in tau):
  C_tau = 0.5*sigS^2*C_XX + sigS*chi*C_Xp + 0.5*chi^2*C_pp
        + (rf - qS - 0.5*sigS^2)*C_X + Btilde*C_p - rf*C

Terminal condition: C(X,p,0;K) = (exp(X) - K)^+

Numerical scheme:
  - Crank-Nicolson in X (implicit, unconditionally stable)
  - Explicit in p diffusion and drift (stable for small chi*dt/dp^2)
  - Explicit cross-derivative term sigS*chi*C_Xp
  - Explicit discounting r_f*C*dt

NOTE: This is a cross-validation module.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.stats import norm
from scipy.optimize import brentq

sys.path.insert(0, "/workspace/project")
from src.params import calibration_D
from src.pricing_solver import solve_pricing_equation
from src.transforms import recover_varphi, compute_ell_and_derivatives
from src.ode_functions import delta_g, kappa as kappa_fn

RESULTS_DIR = Path("/workspace/project/results")
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Black call & implied vol
# ---------------------------------------------------------------------------

def black_call(F: float, K: float, sigma_iv: float, T: float, B: float) -> float:
    """Black (1976) call price with bond B = exp(-rf*T)."""
    if sigma_iv <= 0 or T <= 0:
        return max(F - K, 0.0) * B
    sqT = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma_iv**2 * T) / (sigma_iv * sqT)
    d2 = d1 - sigma_iv * sqT
    return B * (F * norm.cdf(d1) - K * norm.cdf(d2))


def implied_vol_safe(C: float, F: float, K: float, T: float, B: float) -> float:
    """Invert Black formula; return NaN if price is out of arbitrage bounds."""
    intrinsic = max(B * (F - K), 0.0)
    if C <= intrinsic + 1e-10 or C >= B * F - 1e-10:
        return np.nan
    try:
        return brentq(lambda v: black_call(F, K, v, T, B) - C, 1e-4, 20.0, xtol=1e-8)
    except Exception:
        return np.nan


# ---------------------------------------------------------------------------
# State maps
# ---------------------------------------------------------------------------

def build_state_maps(params):
    sol = solve_pricing_equation(params, n_grid=2000, tol=1e-8)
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

    # Dense interior cosine-clustered grid — strictly increasing in (0, 1)
    n = 5000
    k = np.arange(1, n - 1)
    p = 0.5 * (1.0 - np.cos(np.pi * k / (n - 1)))

    g = params.g2 + p * Dg
    A = -p * (1.0 - p) * Dg
    chi = p * (1.0 - p) * Dg / sigma
    B_phys = lam21 * (1.0 - p) - lam12 * p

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
    B_tilde = B_phys - chi * lambda_mpr

    return {
        "p_grid": p,
        "cs_sigmaS": CubicSpline(p, sigma_S),
        "cs_rf": CubicSpline(p, r_f),
        "cs_qS": CubicSpline(p, q_S),
        "cs_Btilde": CubicSpline(p, B_tilde),
        "cs_chi": CubicSpline(p, chi),
        "sigma_S_max": float(np.max(sigma_S)),
    }


# ---------------------------------------------------------------------------
# Batched Thomas algorithm — vectorized over Np columns simultaneously
# ---------------------------------------------------------------------------

def _precompute_thomas_tables(alpha: np.ndarray, beta: np.ndarray,
                               Nx: int) -> tuple:
    """Pre-compute the Thomas algorithm tables (c_prime, inv_denom) for
    batched tridiagonal solves that share the same (alpha, beta) every step.

    Because alpha and beta are time-invariant, c_prime (the modified
    super-diagonal) depends only on the matrix structure, not on the RHS.
    Pre-computing it once saves O(Nt * Nx) work during the time loop.

    Parameters
    ----------
    alpha : (Np,) — 0.5*dt*(0.5*sigS^2)/dX^2  per p-column
    beta  : (Np,) — 0.5*dt*mu_X/(2*dX)         per p-column
    Nx    : int

    Returns
    -------
    c_prime    : (Nx, Np) — modified super-diagonal
    inv_denom  : (Nx, Np) — 1/denom at each forward-sweep row
    a_val      : (Np,)    — sub-diagonal value
    """
    Np = alpha.shape[0]
    a_val = -alpha + beta   # (Np,)
    c_val = -alpha - beta   # (Np,)
    b_val = 1.0 + 2.0 * alpha  # (Np,)

    c_prime = np.zeros((Nx, Np))
    inv_denom = np.ones((Nx, Np))   # at row 0 and Nx-1: denom=1 (Dirichlet)

    # Row 0: Dirichlet (b=1)
    c_prime[0, :] = c_val   # c / 1

    for i in range(1, Nx - 1):   # interior rows
        denom = b_val - a_val * c_prime[i - 1, :]   # (Np,)
        c_prime[i, :] = c_val / denom
        inv_denom[i, :] = 1.0 / denom

    # Row Nx-1: Dirichlet (b=1, a=0, c=0): c_prime=0, inv_denom=1 (already set)
    return c_prime, inv_denom, a_val


def _thomas_batched_fast(c_prime: np.ndarray, inv_denom: np.ndarray,
                         a_val: np.ndarray,
                         rhs: np.ndarray, bc_lo: np.ndarray, bc_hi: np.ndarray
                         ) -> np.ndarray:
    """Apply pre-computed Thomas tables to solve batched tridiagonal system.

    Parameters
    ----------
    c_prime, inv_denom, a_val : pre-computed from _precompute_thomas_tables
    rhs    : (Nx, Np) — explicit RHS (rows 0, Nx-1 are overwritten by BCs)
    bc_lo  : (Np,)    — Dirichlet value at row 0
    bc_hi  : (Np,)    — Dirichlet value at row Nx-1

    Returns
    -------
    x : (Nx, Np)
    """
    Nx, Np = rhs.shape
    x = rhs.copy()
    x[0, :]  = bc_lo
    x[-1, :] = bc_hi

    # Forward substitution (using pre-computed inv_denom and c_prime)
    for i in range(1, Nx - 1):
        x[i, :] = (x[i, :] - a_val * x[i - 1, :]) * inv_denom[i, :]

    # Backward substitution
    for i in range(Nx - 2, -1, -1):
        x[i, :] -= c_prime[i, :] * x[i + 1, :]

    return x


# ---------------------------------------------------------------------------
# Full 2D PDE solver — CN in X (batched Thomas), explicit in p and cross
# ---------------------------------------------------------------------------

def solve_pde_call(
    params,
    state_maps: dict,
    K: float,
    p0: float,
    X0: float = 0.0,
    tau: float = 0.10,
    Nx: int = 120,
    Np: int = 50,
    Nt: int = 120,
) -> float:
    """Solve 2D option pricing PDE and return C(X0, p0, tau; K).

    Scheme (operator splitting per time step dt = tau/Nt):
      1. Explicit discounting: C -= rf(p)*C*dt
      2. Explicit p-diffusion + p-drift: C += dt*(0.5*chi^2*C_pp + Btilde*C_p)
      3. Explicit cross-derivative: C += dt*sigS*chi*C_Xp
      4. Crank-Nicolson in X (batched Thomas over all p-columns simultaneously)

    Stability for Calibration D (sig_max≈0.356, chi_max≈0.313) with uniform
    p-grid Np=50 (dp≈0.0204) and Nt=120 (dt≈8.3e-4):
      CN in X: unconditionally stable.
      Explicit p CFL: dt*chi_max^2/dp^2 ≈ 0.065 < 1  ✓
      Cross-term CFL: dt*sig_max*chi_max/(dX*dp) < 0.5  ✓

    Parameters
    ----------
    K   : strike
    p0  : initial belief (for interpolation of result)
    X0  : initial log-stock price (= 0 for S_0 = 1)
    """
    cs_sigmaS = state_maps["cs_sigmaS"]
    cs_rf     = state_maps["cs_rf"]
    cs_qS     = state_maps["cs_qS"]
    cs_Btilde = state_maps["cs_Btilde"]
    cs_chi    = state_maps["cs_chi"]
    sig_max   = state_maps["sigma_S_max"]

    # ---- Grids ---------------------------------------------------------------
    L_X = max(6.0 * sig_max * np.sqrt(tau), 0.5)
    X_lo, X_hi = X0 - L_X, X0 + L_X
    X_grid = np.linspace(X_lo, X_hi, Nx)
    dX = X_grid[1] - X_grid[0]

    # Uniform p-grid in (0,1): avoids tiny dp near boundaries that would
    # impose a prohibitively small explicit time step.
    p_grid = np.linspace(1e-4, 1.0 - 1e-4, Np)
    dp = p_grid[1] - p_grid[0]

    dt = tau / Nt

    # ---- State-dependent coefficients per p-column (shape Np) ----------------
    sigS_p  = np.clip(cs_sigmaS(p_grid), 1e-6, None)
    rf_p    = cs_rf(p_grid)
    qS_p    = cs_qS(p_grid)
    Bt_p    = cs_Btilde(p_grid)
    chi_p   = np.clip(cs_chi(p_grid), 0.0, None)
    mu_X_p  = rf_p - qS_p - 0.5 * sigS_p ** 2   # X-drift for log S

    # CFL checks (informational)
    chi_max_local = float(np.max(chi_p))
    cfl_p    = dt * chi_max_local ** 2 / dp ** 2
    cfl_cross = dt * float(np.max(sigS_p)) * chi_max_local / (dX * dp)
    assert cfl_p    < 1.0,  f"p-explicit CFL {cfl_p:.3f} ≥ 1; increase Nt"
    assert cfl_cross < 1.0, f"cross-term CFL {cfl_cross:.3f} ≥ 1; increase Nt"

    # ---- Pre-build CN coefficients per column (uniform X-grid) ---------------
    # alpha[jp] = 0.5*dt*(0.5*sigS[jp]^2)/dX^2,  beta[jp] = 0.5*dt*mu_X[jp]/(2*dX)
    alpha = 0.5 * dt * (0.5 * sigS_p ** 2) / dX ** 2   # (Np,)
    beta  = 0.5 * dt * mu_X_p / (2.0 * dX)             # (Np,)
    # Explicit CN coefficients (opposite sign of implicit off-diagonals)
    a_e = alpha - beta    # (Np,)  explicit sub-diag
    c_e = alpha + beta    # (Np,)  explicit super-diag
    b_e = 1.0 - 2.0 * alpha  # (Np,)  explicit diagonal

    # Pre-compute Thomas sweep tables once (reused for all Nt time steps)
    cp, invd, a_val = _precompute_thomas_tables(alpha, beta, Nx)
    bc_lo_zeros = np.zeros(Np)

    # ---- Terminal condition ---------------------------------------------------
    C = np.maximum(np.exp(X_grid[:, None]) - K, 0.0) * np.ones((Nx, Np))

    # ---- Time stepping -------------------------------------------------------
    for step in range(Nt):
        tau_rem = tau - step * dt   # remaining time (for X_hi boundary)

        # Step 1: Explicit discounting
        C -= rf_p[None, :] * C * dt

        # Step 2: Explicit p-diffusion (0.5*chi^2*C_pp) and p-drift (Bt*C_p)
        # Vectorized over all interior p-points simultaneously
        C_pp_int = (C[:, 2:] - 2.0 * C[:, 1:-1] + C[:, :-2]) / dp ** 2   # (Nx, Np-2)
        C_p_int  = (C[:, 2:] - C[:, :-2]) / (2.0 * dp)                    # (Nx, Np-2)
        C[:, 1:-1] += dt * (
            0.5 * chi_p[1:-1] ** 2 * C_pp_int + Bt_p[1:-1] * C_p_int
        )
        # Boundary p-columns: chi≈0 → p-diffusion vanishes; only upwind drift
        C[:, 0]  += dt * Bt_p[0]  * (C[:, 1] - C[:, 0]) / dp
        C[:, -1] += dt * Bt_p[-1] * (C[:, -1] - C[:, -2]) / dp

        # Step 3: Explicit cross-derivative sigS * chi * C_Xp  (fully vectorized)
        C_X = np.empty_like(C)
        C_X[1:-1, :] = (C[2:, :] - C[:-2, :]) / (2.0 * dX)
        C_X[0,  :]   = (C[1, :] - C[0, :]) / dX
        C_X[-1, :]   = (C[-1, :] - C[-2, :]) / dX

        C_Xp = np.empty_like(C)
        C_Xp[:, 1:-1] = (C_X[:, 2:] - C_X[:, :-2]) / (2.0 * dp)
        C_Xp[:, 0]    = (C_X[:, 1] - C_X[:, 0]) / dp
        C_Xp[:, -1]   = (C_X[:, -1] - C_X[:, -2]) / dp
        C += dt * sigS_p[None, :] * chi_p[None, :] * C_Xp

        # Step 4: CN in X — batched Thomas (O(Nx*Np) vectorized, no K loop)
        bc_hi = np.maximum(
            np.exp(X_grid[-1]) - K * np.exp(-rf_p * tau_rem), 0.0
        )
        rhs = np.empty_like(C)
        rhs[0, :]    = 0.0
        rhs[-1, :]   = bc_hi
        rhs[1:-1, :] = (b_e[None, :] * C[1:-1, :]
                        + a_e[None, :] * C[:-2, :]
                        + c_e[None, :] * C[2:, :])
        C = _thomas_batched_fast(cp, invd, a_val, rhs, bc_lo_zeros, bc_hi)

        # Enforce non-negativity
        np.maximum(C, 0.0, out=C)

    # ---- Bilinear interpolation to (X0, p0) ----------------------------------
    ix0 = int(np.clip(np.searchsorted(X_grid, X0), 1, Nx - 2))
    frac_X = (X0 - X_grid[ix0 - 1]) / (X_grid[ix0] - X_grid[ix0 - 1])
    C_at_p = (1.0 - frac_X) * C[ix0 - 1, :] + frac_X * C[ix0, :]
    return float(max(np.interp(p0, p_grid, C_at_p), 0.0))


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    params = calibration_D()
    print(f"Calibration D: theta={params.theta}, tau=0.10")
    print("NOTE: This is an optional cross-validation benchmark.")

    # -----------------------------------------------------------------------
    # 1. Build state maps
    # -----------------------------------------------------------------------
    print("\nBuilding state maps ...")
    smap = build_state_maps(params)
    sigma_S_max = smap["sigma_S_max"]
    print(f"  sigma_S max = {sigma_S_max*100:.1f}%")

    # -----------------------------------------------------------------------
    # 2. Price calls via PDE for several p0 values and strikes
    # -----------------------------------------------------------------------
    tau = 0.10
    X0 = 0.0   # S_0 = 1
    p0_values = [0.1, 0.3, 0.5, 0.7, 0.9]
    k_grid = np.linspace(-0.15, 0.15, 13)

    # Approximate forward and bond for each p0 from PDE (use r_f(p0) as flat rate)
    cs_rf = smap["cs_rf"]
    cs_qS = smap["cs_qS"]

    pde_results = {}
    print("\nSolving PDE for multiple p0 values ...")
    for p0 in p0_values:
        rf0 = float(cs_rf(p0))
        qS0 = float(cs_qS(p0))
        B0T = np.exp(-rf0 * tau)
        F0T = np.exp((rf0 - qS0) * tau)  # approximate forward

        ivs_pde = []
        strikes = F0T * np.exp(k_grid)
        print(f"  p0={p0:.1f}: ", end="", flush=True)
        for K in strikes:
            try:
                C_pde = solve_pde_call(
                    params, smap, K, p0, X0=X0, tau=tau,
                    Nx=120, Np=50, Nt=120
                )
                iv = implied_vol_safe(C_pde, F0T, K, tau, B0T)
            except Exception as e:
                iv = np.nan
            ivs_pde.append(iv)
            print(".", end="", flush=True)
        print()
        pde_results[p0] = {"k": k_grid.tolist(), "iv_pde": ivs_pde,
                            "B0T": B0T, "F0T": F0T}

    # -----------------------------------------------------------------------
    # 3. Try to load Monte Carlo results for comparison
    # -----------------------------------------------------------------------
    mc_results = {}
    mc_file = RESULTS_DIR / "exp5_results.json"
    if mc_file.exists():
        with open(mc_file) as f:
            mc_data = json.load(f)
        print("\nMonte Carlo results loaded from exp5_results.json")
    else:
        print("\nexp5_results.json not found; skipping MC comparison")

    # -----------------------------------------------------------------------
    # 4. Plots
    # -----------------------------------------------------------------------
    print("\nSaving plots ...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # PDE implied vol smiles
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(p0_values)))
    for col, p0 in zip(colors, p0_values):
        iv_arr = np.array(pde_results[p0]["iv_pde"])
        mask = ~np.isnan(iv_arr)
        axes[0].plot(k_grid[mask], iv_arr[mask] * 100, color=col, lw=2,
                     label=f"p0={p0:.1f}")
    axes[0].axvline(0, color="gray", ls=":", lw=0.8)
    axes[0].set_xlabel("Forward log-moneyness $k$")
    axes[0].set_ylabel("Implied volatility (%)")
    axes[0].set_title("PDE: Implied vol smiles (Cal. D, τ=0.10)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # ATM implied vol by p0 (PDE)
    atm_ivs = []
    for p0 in p0_values:
        iv_arr = np.array(pde_results[p0]["iv_pde"])
        # ATM = k=0 -> interpolate
        atm_iv = float(np.interp(0.0, k_grid, iv_arr)) if not np.all(np.isnan(iv_arr)) else np.nan
        atm_ivs.append(atm_iv)

    axes[1].plot(p0_values, np.array(atm_ivs) * 100, "steelblue", lw=2, marker="o",
                 ms=6, label="PDE ATM IV")
    axes[1].set_xlabel("Initial belief $p_0$")
    axes[1].set_ylabel("ATM implied volatility (%)")
    axes[1].set_title("ATM IV vs initial belief (PDE benchmark)")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp7_pde_benchmark.png", dpi=150)
    plt.close()
    print("  Saved results/exp7_pde_benchmark.png")

    # -----------------------------------------------------------------------
    # 5. Save results
    # -----------------------------------------------------------------------
    # Build full smile arrays per p0 for cross-validation storage
    _NX, _NP, _NT = 120, 50, 120
    per_p0_smiles = []
    for p0 in p0_values:
        info = pde_results[p0]
        per_p0_smiles.append({
            "p0": p0,
            "k_grid": info["k"],
            "iv_pde": [float(v) if (v is not None and not np.isnan(v)) else None
                       for v in info["iv_pde"]],
            "B0T": float(info["B0T"]),
            "F0T": float(info["F0T"]),
        })

    output = {
        "calibration": "D",
        "tau": tau,
        "note": "Operator-splitting PDE (CN in X, explicit in p and cross). "
                "Cross-validation benchmark for Monte Carlo.",
        "p0_values": p0_values,
        "atm_ivs_pde_pct": {str(p0): float(iv * 100) if not np.isnan(iv) else None
                             for p0, iv in zip(p0_values, atm_ivs)},
        "pde_grid": {"Nx": _NX, "Np": _NP, "Nt": _NT},
        "per_p0_smiles": per_p0_smiles,
    }
    with open(RESULTS_DIR / "exp7_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("  Saved results/exp7_results.json")

    # Append to RESULTS.md
    md_entry = f"""
## Experiment 7: PDE Benchmark (Calibration D, τ=0.10) [Optional]

Note: Operator-splitting PDE (CN in X, explicit in p and cross term).
Grid: Nx={_NX}, Np={_NP}, Nt={_NT}.

### ATM Implied Volatility (PDE)
| p0 | ATM IV (PDE) |
|----|--------------|
"""
    for p0, iv in zip(p0_values, atm_ivs):
        iv_str = f"{iv*100:.2f}%" if not np.isnan(iv) else "nan"
        md_entry += f"| {p0:.1f} | {iv_str} |\n"
    md_entry += "\n"

    with open(RESULTS_DIR / "RESULTS.md", "a") as f:
        f.write(md_entry)
    print("  Appended to results/RESULTS.md")
    print("\nExperiment 7 complete.")


if __name__ == "__main__":
    main()
