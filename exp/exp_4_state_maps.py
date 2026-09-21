"""Experiment 4: Belief-dependent stock volatility, short rate, and risk-neutral state dynamics.

Computes all state-dependent quantities for the option-pricing section under Calibration D.
Validates reported ranges and interior maximum of stock volatility near p*=0.486.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import minimize_scalar

sys.path.insert(0, "/workspace/project")
from src.params import calibration_D
from src.pricing_solver import solve_pricing_equation
from src.transforms import recover_varphi, compute_ell_and_derivatives
from src.ode_functions import delta_g, chi_p, c_p, kappa as kappa_fn

RESULTS_DIR = Path("/workspace/project/results")
RESULTS_DIR.mkdir(exist_ok=True)


def compute_state_maps(params, p_grid: np.ndarray, cs_varphi, cs_ell) -> dict:
    """Compute all state-dependent quantities on p_grid.

    Parameters
    ----------
    params     : ModelParams (Calibration D)
    p_grid     : dense belief grid
    cs_varphi  : CubicSpline of varphi(p)
    cs_ell     : CubicSpline of ell(p) = log(varphi(p))

    Returns
    -------
    dict of arrays: g, chi, d, sigma_S, r_f, q_S, lambda_mpr, B_tilde
    """
    Dg = delta_g(params)
    theta = params.theta
    gamma = params.gamma
    sigma = params.sigma
    lam12 = params.lam12
    lam21 = params.lam21
    psi = params.psi  # = 1/(1 - 1/theta) = 5 for theta=0.25

    kappa = kappa_fn(params)

    # Basic state functions
    g = params.g2 + p_grid * Dg
    A = -p_grid * (1.0 - p_grid) * Dg
    chi = p_grid * (1.0 - p_grid) * Dg / sigma
    B_phys = lam21 * (1.0 - p_grid) - lam12 * p_grid

    # Valuation function derivatives
    varphi = cs_varphi(p_grid)
    dell = cs_ell(p_grid, 1)  # ell'(p)

    # d(p) = A(p) * ell'(p)
    d = A * dell

    # Stock volatility: sigma_S(p) = sigma + ell'(p)*chi(p)
    sigma_S = sigma + dell * chi

    # Dividend yield: q_S(p) = 1/varphi(p)
    q_S = 1.0 / varphi

    # Short rate: r_f(p) = g(p)/psi + (theta-1)*(d(p)^2/(2*sigma^2) - d(p)) + kappa/theta - gamma*sigma^2
    r_f = (g / psi
           + (theta - 1.0) * (d**2 / (2.0 * sigma**2) - d)
           + kappa / theta
           - gamma * sigma**2)

    # Market price of risk: lambda(p) = gamma*sigma + (1-theta)*chi(p)*ell'(p)
    lambda_mpr = gamma * sigma + (1.0 - theta) * chi * dell

    # Risk-neutral belief drift: B_tilde(p) = B(p) - chi(p)*lambda(p)
    B_tilde = B_phys - chi * lambda_mpr

    return {
        "g": g,
        "chi": chi,
        "A": A,
        "d": d,
        "sigma_S": sigma_S,
        "q_S": q_S,
        "r_f": r_f,
        "lambda_mpr": lambda_mpr,
        "B_tilde": B_tilde,
        "varphi": varphi,
        "dell": dell,
    }


def find_p_star(p_grid: np.ndarray, sigma_S: np.ndarray, cs_sigmaS) -> float:
    """Find p* = argmax sigma_S(p) by grid search + local refinement."""
    idx_coarse = np.argmax(sigma_S)
    p_lo = max(p_grid[max(idx_coarse - 10, 0)], 0.01)
    p_hi = min(p_grid[min(idx_coarse + 10, len(p_grid) - 1)], 0.99)

    result = minimize_scalar(
        lambda p: -float(cs_sigmaS(p)),
        bounds=(p_lo, p_hi),
        method="bounded",
    )
    return float(result.x)


def main():
    params = calibration_D()
    print(f"Calibration D: theta={params.theta}, psi={params.psi:.1f}")
    print(f"  Delta_g={delta_g(params):.3f}, kappa={kappa_fn(params):.6f}")

    # Admissibility check
    p_check = np.linspace(0, 1, 1000)
    c_vals = c_p(p_check, params)
    print(f"  min c(p) = {c_vals.min():.6f} (paper: ~0.005128)")
    assert c_vals.min() > 0, "c(p) must be positive"

    # -----------------------------------------------------------------------
    # 1. Solve pricing equation
    # -----------------------------------------------------------------------
    print("\nSolving pricing equation under Calibration D ...")
    sol = solve_pricing_equation(params, n_grid=2000, tol=1e-8)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta)
    ell, dell, ddell, cs_ell = compute_ell_and_derivatives(
        sol["p_grid"], trans["varphi"], trans["cs_varphi"]
    )
    cs_varphi = trans["cs_varphi"]
    print(f"  Solver success: {sol['success']}")

    # -----------------------------------------------------------------------
    # 2. Dense evaluation grid
    # -----------------------------------------------------------------------
    n_dense = 5000
    # Interior cosine-clustered grid — strictly increasing in (0, 1)
    k_dense = np.arange(1, n_dense - 1)
    p_dense = 0.5 * (1.0 - np.cos(np.pi * k_dense / (n_dense - 1)))

    maps = compute_state_maps(params, p_dense, cs_varphi, cs_ell)

    sigma_S = maps["sigma_S"]
    r_f = maps["r_f"]
    q_S = maps["q_S"]
    lambda_mpr = maps["lambda_mpr"]
    B_tilde = maps["B_tilde"]
    varphi_dense = maps["varphi"]

    # -----------------------------------------------------------------------
    # 3. Volatility maximum and ranges
    # -----------------------------------------------------------------------
    cs_sigmaS = CubicSpline(p_dense, sigma_S)
    p_star = find_p_star(p_dense, sigma_S, cs_sigmaS)
    sigmaS_star = float(cs_sigmaS(p_star))

    print(f"\nVolatility analysis:")
    print(f"  min sigma_S = {sigma_S.min()*100:.2f}% (paper: ~4%)")
    print(f"  max sigma_S = {sigma_S.max()*100:.2f}% (paper: ~35.6%)")
    print(f"  p* = {p_star:.4f} (paper: ~0.486)")
    print(f"  sigma_S(p*) = {sigmaS_star*100:.2f}%")

    print(f"\nShort rate analysis:")
    print(f"  min r_f = {r_f.min()*100:.2f}% (paper: ~1.17%)")
    print(f"  max r_f = {r_f.max()*100:.2f}% (paper: ~6.92%)")

    # -----------------------------------------------------------------------
    # 4. Robustness: PCHIP interpolant
    # -----------------------------------------------------------------------
    print("\nRobustness check (PCHIP) ...")
    trans_pchip = recover_varphi(
        sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta, use_pchip=True
    )
    varphi_pchip = trans_pchip["varphi"]
    ell_pchip_vals = np.log(trans_pchip["cs_varphi"](p_dense))
    cs_ell_pchip = CubicSpline(p_dense, ell_pchip_vals)

    maps_pchip = compute_state_maps(params, p_dense, trans_pchip["cs_varphi"], cs_ell_pchip)
    cs_sigmaS_pchip = CubicSpline(p_dense, maps_pchip["sigma_S"])
    p_star_pchip = find_p_star(p_dense, maps_pchip["sigma_S"], cs_sigmaS_pchip)
    print(f"  p* (PCHIP) = {p_star_pchip:.4f}")
    print(f"  sigma_S range (PCHIP): [{maps_pchip['sigma_S'].min()*100:.2f}%, {maps_pchip['sigma_S'].max()*100:.2f}%]")

    # -----------------------------------------------------------------------
    # 5. Plots
    # -----------------------------------------------------------------------
    print("\nSaving plots ...")

    fig, axes = plt.subplots(3, 3, figsize=(14, 12))

    # varphi
    axes[0, 0].plot(p_dense, varphi_dense, "steelblue", lw=2)
    axes[0, 0].set_xlabel("Belief $p$")
    axes[0, 0].set_ylabel("$\\varphi(p)$")
    axes[0, 0].set_title("Price-dividend ratio $\\varphi(p)$")

    # sigma_S
    axes[0, 1].plot(p_dense, sigma_S * 100, "darkorange", lw=2)
    axes[0, 1].axvline(p_star, color="red", ls="--", lw=1.2, label=f"$p^*={p_star:.3f}$")
    axes[0, 1].axhline(params.sigma * 100, color="gray", ls=":", lw=1.0, label=f"$\\sigma$={params.sigma*100:.0f}%")
    axes[0, 1].set_xlabel("Belief $p$")
    axes[0, 1].set_ylabel("$\\sigma_S(p)$ (%)")
    axes[0, 1].set_title("Stock volatility $\\sigma_S(p)$")
    axes[0, 1].legend(fontsize=8)

    # sigma_S - sigma (learning premium)
    axes[0, 2].plot(p_dense, (sigma_S - params.sigma) * 100, "purple", lw=2)
    axes[0, 2].axvline(p_star, color="red", ls="--", lw=1.2)
    axes[0, 2].set_xlabel("Belief $p$")
    axes[0, 2].set_ylabel("$\\sigma_S - \\sigma$ (%)")
    axes[0, 2].set_title("Volatility learning premium")

    # r_f
    axes[1, 0].plot(p_dense, r_f * 100, "darkgreen", lw=2)
    axes[1, 0].axvline(p_star, color="red", ls="--", lw=1.2)
    axes[1, 0].set_xlabel("Belief $p$")
    axes[1, 0].set_ylabel("$r_f(p)$ (%)")
    axes[1, 0].set_title("Risk-free rate $r_f(p)$")

    # q_S
    axes[1, 1].plot(p_dense, q_S * 100, "brown", lw=2)
    axes[1, 1].set_xlabel("Belief $p$")
    axes[1, 1].set_ylabel("$q_S(p)$ = 1/φ (%)")
    axes[1, 1].set_title("Dividend yield $q_S(p)$")

    # lambda_mpr
    axes[1, 2].plot(p_dense, lambda_mpr, "teal", lw=2)
    axes[1, 2].axvline(p_star, color="red", ls="--", lw=1.2)
    axes[1, 2].set_xlabel("Belief $p$")
    axes[1, 2].set_ylabel("$\\lambda(p)$")
    axes[1, 2].set_title("Market price of risk $\\lambda(p)$")

    # B_tilde
    axes[2, 0].plot(p_dense, B_tilde, "navy", lw=2)
    axes[2, 0].axhline(0, color="gray", ls=":", lw=0.8)
    axes[2, 0].axvline(p_star, color="red", ls="--", lw=1.2)
    axes[2, 0].set_xlabel("Belief $p$")
    axes[2, 0].set_ylabel("$\\widetilde{B}(p)$")
    axes[2, 0].set_title("Risk-neutral belief drift $\\widetilde{B}(p)$")

    # chi(p)
    chi_arr = maps["chi"]
    axes[2, 1].plot(p_dense, chi_arr, "olive", lw=2)
    axes[2, 1].axvline(p_star, color="red", ls="--", lw=1.2)
    axes[2, 1].set_xlabel("Belief $p$")
    axes[2, 1].set_ylabel("$\\chi(p)$")
    axes[2, 1].set_title("Belief diffusion $\\chi(p)$")

    # Composite: sigma_S with chi*(sigma_S - sigma)/sigma_S overlay
    axes[2, 2].plot(p_dense, sigma_S * 100, "darkorange", lw=2, label="$\\sigma_S(p)$")
    axes[2, 2].plot(p_dense[::10], (maps_pchip["sigma_S"] * 100)[::10],
                    "k--", lw=1.2, ms=3, label="PCHIP check")
    axes[2, 2].axvline(p_star, color="red", ls="--", lw=1.2, label=f"$p^*$={p_star:.3f}")
    axes[2, 2].set_xlabel("Belief $p$")
    axes[2, 2].set_ylabel("$\\sigma_S(p)$ (%)")
    axes[2, 2].set_title("Volatility: CubicSpline vs PCHIP")
    axes[2, 2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp4_state_maps.png", dpi=150)
    plt.close()
    print("  Saved results/exp4_state_maps.png")

    # -----------------------------------------------------------------------
    # 6. Save interpolants as numpy arrays for downstream experiments
    # -----------------------------------------------------------------------
    np.savez(
        RESULTS_DIR / "exp4_state_maps.npz",
        p_dense=p_dense,
        varphi=varphi_dense,
        sigma_S=sigma_S,
        r_f=r_f,
        q_S=q_S,
        lambda_mpr=lambda_mpr,
        B_tilde=B_tilde,
        chi=chi_arr,
        p_star=p_star,
    )
    print("  Saved results/exp4_state_maps.npz")

    # -----------------------------------------------------------------------
    # 7. Save JSON results
    # -----------------------------------------------------------------------
    results = {
        "calibration": "D",
        "theta": params.theta,
        "psi": params.psi,
        "kappa": float(kappa_fn(params)),
        "min_c": float(c_vals.min()),
        "paper_min_c": 0.005128,
        "sigma_S_min_pct": float(sigma_S.min() * 100),
        "sigma_S_max_pct": float(sigma_S.max() * 100),
        "paper_sigma_S_min_pct": 4.0,
        "paper_sigma_S_max_pct": 35.6,
        "p_star": p_star,
        "paper_p_star": 0.486,
        "r_f_min_pct": float(r_f.min() * 100),
        "r_f_max_pct": float(r_f.max() * 100),
        "paper_r_f_min_pct": 1.17,
        "paper_r_f_max_pct": 6.92,
        "p_star_pchip": p_star_pchip,
        "solver_success": sol["success"],
    }
    with open(RESULTS_DIR / "exp4_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("  Saved results/exp4_results.json")

    # -----------------------------------------------------------------------
    # 8. Append to RESULTS.md
    # -----------------------------------------------------------------------
    md_entry = f"""
## Experiment 4: State-Dependent Maps (Calibration D)

| Quantity | Computed | Paper |
|----------|----------|-------|
| min c(p) | {c_vals.min():.6f} | ~0.005128 |
| sigma_S min | {sigma_S.min()*100:.2f}% | ~4% |
| sigma_S max | {sigma_S.max()*100:.2f}% | ~35.6% |
| p* (argmax sigma_S) | {p_star:.4f} | ~0.486 |
| r_f min | {r_f.min()*100:.2f}% | ~1.17% |
| r_f max | {r_f.max()*100:.2f}% | ~6.92% |

"""
    with open(RESULTS_DIR / "RESULTS.md", "a") as f:
        f.write(md_entry)
    print("  Appended to results/RESULTS.md")
    print("\nExperiment 4 complete.")


if __name__ == "__main__":
    main()
