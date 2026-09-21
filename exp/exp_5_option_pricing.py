"""Experiment 5: Risk-neutral Monte Carlo option pricing, implied vol smiles, risk reversals.

Prices European calls under the model's risk-neutral dynamics and reproduces
belief-dependent implied-volatility smile patterns.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.insert(0, "/workspace/project")
from src.params import calibration_D
from src.pricing_solver import solve_pricing_equation
from src.transforms import recover_varphi, compute_ell_and_derivatives
from src.ode_functions import delta_g, kappa as kappa_fn, c_p

RESULTS_DIR = Path("/workspace/project/results")
RESULTS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------------------------------
# Simulation settings (tractable but meaningful)
# -----------------------------------------------------------------------
N_PATHS = 65_536       # paths for smile estimation
N_PATHS_RR = 32_768    # paths for risk reversals
N_STEPS = 512          # time steps per maturity
TAU = 0.10             # maturity
SEED = 42


# ---------------------------------------------------------------------------
# Helper: Black-Scholes call pricing and implied vol inversion
# ---------------------------------------------------------------------------

def black_call(F: float, K: float, sigma_iv: float, T: float, B: float) -> float:
    """Black model call price: C = B*(F*N(d1) - K*N(d2))."""
    if sigma_iv <= 0 or T <= 0:
        return max(F - K, 0.0) * B
    sqrtT = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma_iv**2 * T) / (sigma_iv * sqrtT)
    d2 = d1 - sigma_iv * sqrtT
    return B * (F * norm.cdf(d1) - K * norm.cdf(d2))


def implied_vol(C_mkt: float, F: float, K: float, T: float, B: float) -> float:
    """Invert Black's formula for implied volatility via Brent's method."""
    intrinsic = max(B * (F - K), 0.0)
    upper_bound = B * F  # call cannot exceed discounted forward
    if C_mkt <= intrinsic + 1e-12 * B:
        return 0.0
    if C_mkt >= upper_bound - 1e-12 * B:
        return np.nan

    def obj(v):
        return black_call(F, K, v, T, B) - C_mkt

    try:
        return brentq(obj, 1e-6, 10.0, xtol=1e-8)
    except (ValueError, RuntimeError):
        return np.nan


# ---------------------------------------------------------------------------
# Compute state maps from pricing solution
# ---------------------------------------------------------------------------

def build_state_maps(params, p_sol, varphi_sol, cs_varphi, cs_ell):
    """Return interpolants for all state-dependent functions on a dense grid."""
    Dg = delta_g(params)
    theta = params.theta
    gamma = params.gamma
    sigma = params.sigma
    lam12 = params.lam12
    lam21 = params.lam21
    psi = params.psi
    kappa = kappa_fn(params)

    n = 5000
    # Interior cosine-clustered grid — strictly increasing in (0, 1)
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

    # Build CubicSpline interpolants
    cs_sigmaS = CubicSpline(p, sigma_S)
    cs_rf = CubicSpline(p, r_f)
    cs_qS = CubicSpline(p, q_S)
    cs_Btilde = CubicSpline(p, B_tilde)
    cs_chi = CubicSpline(p, chi)

    return {
        "p": p,
        "sigma_S": sigma_S,
        "r_f": r_f,
        "q_S": q_S,
        "B_tilde": B_tilde,
        "chi": chi,
        "cs_sigmaS": cs_sigmaS,
        "cs_rf": cs_rf,
        "cs_qS": cs_qS,
        "cs_Btilde": cs_Btilde,
        "cs_chi": cs_chi,
        "Dg_over_sigma": Dg / sigma,  # = chi/(p*(1-p)) i.e. sigma_y constant
    }


# ---------------------------------------------------------------------------
# Risk-neutral simulation
# ---------------------------------------------------------------------------

def logit(p): return np.log(p / (1.0 - p))
def sigmoid(y): return 1.0 / (1.0 + np.exp(-y))


def logit_drift_Q(p, B_tilde, chi, Dg_over_sigma):
    """Risk-neutral drift of y=logit(p) by Itô's lemma."""
    pq = p * (1.0 - p)
    drift_y = B_tilde / pq + 0.5 * (Dg_over_sigma)**2 * (2.0 * p - 1.0)
    return drift_y


def simulate_rn_paths(
    params,
    state_maps: dict,
    p0: float,
    n_paths: int,
    n_steps: int,
    tau: float,
    seed: int,
) -> dict:
    """Simulate risk-neutral paths, compute discount factors and terminal stock prices.

    Returns dict with:
      S_T     : terminal stock price (n_paths,)
      M       : path discount factor exp(-integral r_f dt) (n_paths,)
    """
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    Dg_over_sigma = state_maps["Dg_over_sigma"]

    cs_sigmaS = state_maps["cs_sigmaS"]
    cs_rf = state_maps["cs_rf"]
    cs_qS = state_maps["cs_qS"]
    cs_Btilde = state_maps["cs_Btilde"]

    # Antithetic Brownian increments
    half = n_paths // 2
    y = np.full(n_paths, logit(np.float64(p0)))
    logS = np.zeros(n_paths)
    cum_rf = np.zeros(n_paths)

    for _ in range(n_steps):
        Z_half = rng.standard_normal(half)
        Z = np.concatenate([Z_half, -Z_half])

        p = np.clip(sigmoid(y), 1e-7, 1.0 - 1e-7)

        sigS = cs_sigmaS(p)
        rf = cs_rf(p)
        qS = cs_qS(p)
        Bt = cs_Btilde(p)

        # Log-Euler for stock
        drift_logS = rf - qS - 0.5 * sigS**2
        logS += drift_logS * dt + sigS * np.sqrt(dt) * Z

        # Discount accumulation
        cum_rf += rf * dt

        # Logit-Euler for belief
        drift_y = logit_drift_Q(p, Bt, None, Dg_over_sigma)
        y += drift_y * dt + Dg_over_sigma * np.sqrt(dt) * Z

    S_T = np.exp(logS)  # S_0 = 1
    M = np.exp(-cum_rf)  # discount factor

    return {"S_T": S_T, "M": M}


def price_calls(paths: dict, strikes: np.ndarray) -> tuple:
    """Compute discounted call prices, bond, and forward from simulated paths."""
    S_T = paths["S_T"]
    M = paths["M"]

    B0T = float(np.mean(M))
    F0T = float(np.mean(M * S_T)) / B0T

    n_K = len(strikes)
    C0 = np.zeros(n_K)
    for i, K in enumerate(strikes):
        C0[i] = float(np.mean(M * np.maximum(S_T - K, 0.0)))

    return C0, B0T, F0T


def price_and_iv(
    params,
    state_maps: dict,
    p0: float,
    k_grid: np.ndarray,
    n_paths: int,
    n_steps: int,
    tau: float,
    seed: int,
) -> dict:
    """Price calls and compute implied volatilities for a given initial belief p0."""
    paths = simulate_rn_paths(params, state_maps, p0, n_paths, n_steps, tau, seed)
    B0T = float(np.mean(paths["M"]))
    F0T = float(np.mean(paths["M"] * paths["S_T"])) / B0T

    strikes = F0T * np.exp(k_grid)
    C0, _, _ = price_calls(paths, strikes)

    ivs = np.array([
        implied_vol(C0[i], F0T, K, tau, B0T) if C0[i] > 0 else np.nan
        for i, K in enumerate(strikes)
    ])

    return {"k": k_grid, "iv": ivs, "B0T": B0T, "F0T": F0T, "C0": C0}


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    params = calibration_D()
    print(f"Calibration D: theta={params.theta}, psi={params.psi:.1f}, tau={TAU}")

    # -----------------------------------------------------------------------
    # 1. Solve pricing equation
    # -----------------------------------------------------------------------
    print("\nSolving pricing equation ...")
    sol = solve_pricing_equation(params, n_grid=2000, tol=1e-8)
    trans = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta)
    _, _, _, cs_ell = compute_ell_and_derivatives(
        sol["p_grid"], trans["varphi"], trans["cs_varphi"]
    )
    state_maps = build_state_maps(
        params, sol["p_grid"], trans["varphi"], trans["cs_varphi"], cs_ell
    )

    # Find p*
    idx_star = np.argmax(state_maps["sigma_S"])
    p_star = float(state_maps["p"][idx_star])
    print(f"  p* ≈ {p_star:.4f}")

    # -----------------------------------------------------------------------
    # 2. Compute implied vol smiles for several initial beliefs
    # -----------------------------------------------------------------------
    k_grid = np.linspace(-0.20, 0.20, 41)
    p0_values = [0.1, 0.3, p_star, 0.7, 0.9]
    p0_labels = [f"p0={v:.3f}" for v in p0_values]

    print("\nComputing implied vol smiles ...")
    smile_results = {}
    for i, p0 in enumerate(p0_values):
        print(f"  p0={p0:.3f} ...", end=" ", flush=True)
        res = price_and_iv(
            params, state_maps, p0, k_grid,
            N_PATHS, N_STEPS, TAU, SEED + i
        )
        smile_results[p0] = res
        print(f"IV range: [{np.nanmin(res['iv'])*100:.1f}%, {np.nanmax(res['iv'])*100:.1f}%]")

    # -----------------------------------------------------------------------
    # 3. Risk reversals at k=0.07
    # -----------------------------------------------------------------------
    print("\nComputing risk reversals ...")
    k_rr_hat = 0.07
    p0_rr_grid = [0.05, 0.1, 0.2, 0.3, 0.4, p_star, 0.55, 0.7, 0.8, 0.9, 0.95]
    k_rr = np.array([-k_rr_hat, k_rr_hat])
    rr_vals = {}

    for p0 in p0_rr_grid:
        seed_p = int(SEED + 100 * p0)
        paths = simulate_rn_paths(params, state_maps, p0, N_PATHS_RR, N_STEPS, TAU, seed_p)
        B0T = float(np.mean(paths["M"]))
        F0T = float(np.mean(paths["M"] * paths["S_T"])) / B0T
        strikes = F0T * np.exp(k_rr)
        C0, _, _ = price_calls(paths, strikes)
        iv_lo = implied_vol(C0[0], F0T, strikes[0], TAU, B0T)
        iv_hi = implied_vol(C0[1], F0T, strikes[1], TAU, B0T)
        rr = (iv_hi - iv_lo) if (not np.isnan(iv_lo) and not np.isnan(iv_hi)) else np.nan
        rr_vals[float(p0)] = rr
        print(f"  p0={p0:.2f}: RR({k_rr_hat}) = {rr*100:.3f}%")

    # -----------------------------------------------------------------------
    # 4. Plots
    # -----------------------------------------------------------------------
    print("\nSaving plots ...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Figure A: Implied vol smiles
    colors = ["steelblue", "darkorange", "red", "darkgreen", "purple"]
    for col, p0, label in zip(colors, p0_values, p0_labels):
        iv = smile_results[p0]["iv"]
        mask = ~np.isnan(iv)
        axes[0].plot(k_grid[mask], iv[mask] * 100, color=col, lw=2, label=label)
    axes[0].axvline(0, color="gray", ls=":", lw=0.8)
    axes[0].set_xlabel("Forward log-moneyness $k = \\log(K/F)$")
    axes[0].set_ylabel("Implied volatility (%)")
    axes[0].set_title("Implied volatility smiles by initial belief (Cal. D, τ=0.10)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Figure B: Risk reversals
    p0_arr = np.array(list(rr_vals.keys()))
    rr_arr = np.array([rr_vals[p] for p in p0_arr])
    mask_rr = ~np.isnan(rr_arr)
    axes[1].plot(p0_arr[mask_rr], rr_arr[mask_rr] * 100, "steelblue", lw=2, marker="o", ms=4)
    axes[1].axhline(0, color="gray", ls="--", lw=0.8)
    axes[1].axvline(p_star, color="red", ls="--", lw=1.2, label=f"$p^*$={p_star:.3f}")
    axes[1].set_xlabel("Initial belief $p_0$")
    axes[1].set_ylabel(f"Risk reversal RR({k_rr_hat}) (%)")
    axes[1].set_title(f"Risk reversal $\\hat{{k}}={k_rr_hat}$ vs initial belief")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp5_option_pricing.png", dpi=150)
    plt.close()
    print("  Saved results/exp5_option_pricing.png")

    # -----------------------------------------------------------------------
    # 5. Save results
    # -----------------------------------------------------------------------
    # Determine smile slopes (low p0: upward, high p0: downward)
    def smile_slope(iv_arr, k_arr):
        mid = len(k_arr) // 2
        left = np.nanmean(iv_arr[:mid])
        right = np.nanmean(iv_arr[mid:])
        return float(right - left)

    slopes = {
        float(p0): smile_slope(smile_results[p0]["iv"], k_grid)
        for p0 in p0_values
    }

    results = {
        "calibration": "D",
        "tau": TAU,
        "n_paths": N_PATHS,
        "n_steps": N_STEPS,
        "p_star": p_star,
        "k_hat": k_rr_hat,
        "risk_reversals_pct": {str(p): float(v * 100) if not np.isnan(v) else None
                                for p, v in rr_vals.items()},
        "smile_slopes": slopes,
        "implied_vols_at_ATM_pct": {
            str(p0): float(np.interp(0.0, k_grid, smile_results[p0]["iv"]) * 100)
            for p0 in p0_values
        },
    }
    with open(RESULTS_DIR / "exp5_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("  Saved results/exp5_results.json")

    # -----------------------------------------------------------------------
    # 6. Append to RESULTS.md
    # -----------------------------------------------------------------------
    rr_row = " | ".join([f"{rr_vals[p]*100:.3f}%" if not np.isnan(rr_vals[p]) else "nan"
                          for p in sorted(rr_vals.keys())])
    md_entry = f"""
## Experiment 5: Risk-Neutral Option Pricing (Calibration D)

- τ = {TAU}, N_paths = {N_PATHS:,}, N_steps = {N_STEPS}
- p* = {p_star:.4f}

### Implied vol smile slopes (positive = upward, negative = downward)
| p0 | slope |
|----|-------|
"""
    for p0, slp in slopes.items():
        md_entry += f"| {p0:.3f} | {slp*100:.3f}% |\n"

    md_entry += "\n### Risk reversals at k̂=0.07\n"
    for p0 in sorted(rr_vals.keys()):
        rr = rr_vals[p0]
        rr_str = f"{rr*100:.3f}%" if not np.isnan(rr) else "nan"
        md_entry += f"- p0={p0:.2f}: {rr_str}\n"
    md_entry += "\n"

    with open(RESULTS_DIR / "RESULTS.md", "a") as f:
        f.write(md_entry)
    print("  Appended to results/RESULTS.md")
    print("\nExperiment 5 complete.")


if __name__ == "__main__":
    main()
