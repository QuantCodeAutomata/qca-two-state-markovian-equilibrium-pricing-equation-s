"""Experiment 6: Short-maturity risk-neutral skewness asymptotics and ATM skew sign mechanism.

Tests the asymptotic expansion Skew_t^Q(tau) = 3*chi(p)*sigma_S'(p)/sigma_S(p)*sqrt(tau) + o(sqrt(tau)).
Verifies that skew changes sign near p* = argmax sigma_S.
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
from src.ode_functions import delta_g, kappa as kappa_fn

RESULTS_DIR = Path("/workspace/project/results")
RESULTS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------------------------------
# Simulation settings
# -----------------------------------------------------------------------
N_PATHS_SKEW = 65_536   # paths for direct skewness (repeated independently)
N_BATCHES = 4            # number of independent batches for uncertainty
N_PATHS_ATM = 32_768     # paths for ATM skew from option prices
N_STEPS_BASE = 512       # steps for tau=0.10, scaled for smaller tau
SEED_BASE = 42


# ---------------------------------------------------------------------------
# Black call & implied vol
# ---------------------------------------------------------------------------

def black_call(F, K, sigma_iv, T, B):
    if sigma_iv <= 0 or T <= 0:
        return max(F - K, 0.0) * B
    sqT = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma_iv**2 * T) / (sigma_iv * sqT)
    d2 = d1 - sigma_iv * sqT
    return B * (F * norm.cdf(d1) - K * norm.cdf(d2))


def implied_vol_safe(C, F, K, T, B):
    intrinsic = max(B * (F - K), 0.0)
    if C <= intrinsic + 1e-12 * B or C >= B * F:
        return np.nan
    try:
        return brentq(lambda v: black_call(F, K, v, T, B) - C, 1e-6, 10.0, xtol=1e-8)
    except (ValueError, RuntimeError):
        return np.nan


# ---------------------------------------------------------------------------
# State maps (same as exp_4/5)
# ---------------------------------------------------------------------------

def logit(p): return np.log(p / (1.0 - p))
def sigmoid(y): return 1.0 / (1.0 + np.exp(-y))


def build_state_maps_dense(params):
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

    cs_sigmaS = CubicSpline(p, sigma_S)
    cs_rf = CubicSpline(p, r_f)
    cs_qS = CubicSpline(p, q_S)
    cs_Btilde = CubicSpline(p, B_tilde)

    return {
        "p": p, "sigma_S": sigma_S, "r_f": r_f, "q_S": q_S,
        "B_tilde": B_tilde, "chi": chi,
        "cs_sigmaS": cs_sigmaS, "cs_rf": cs_rf,
        "cs_qS": cs_qS, "cs_Btilde": cs_Btilde,
        "Dg_over_sigma": Dg / sigma,
        "cs_ell": cs_ell,
    }


# ---------------------------------------------------------------------------
# Risk-neutral simulation
# ---------------------------------------------------------------------------

def simulate_terminal_log_returns(
    params, state_maps, p0, n_paths, n_steps, tau, seed
):
    """Return terminal log returns X_tau - X_0 = log(S_tau/S_0) under Q."""
    rng = np.random.default_rng(seed)
    dt = tau / n_steps
    Dg_sig = state_maps["Dg_over_sigma"]
    cs_sigmaS = state_maps["cs_sigmaS"]
    cs_rf = state_maps["cs_rf"]
    cs_qS = state_maps["cs_qS"]
    cs_Btilde = state_maps["cs_Btilde"]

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

        logS += (rf - qS - 0.5 * sigS**2) * dt + sigS * np.sqrt(dt) * Z
        cum_rf += rf * dt

        pq = p * (1.0 - p)
        drift_y = Bt / pq + 0.5 * Dg_sig**2 * (2.0 * p - 1.0)
        y += drift_y * dt + Dg_sig * np.sqrt(dt) * Z

    M = np.exp(-cum_rf)
    return logS, M


def compute_skewness(logret):
    """Standardized skewness: m3/m2^(3/2) for centered log-returns."""
    mu = np.mean(logret)
    centered = logret - mu
    m2 = np.mean(centered**2)
    m3 = np.mean(centered**3)
    if m2 < 1e-20:
        return 0.0
    return float(m3 / m2**1.5)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    params = calibration_D()
    sigma = params.sigma
    Dg = delta_g(params)
    print(f"Calibration D: theta={params.theta}, Dg={Dg}, sigma={sigma}")

    # -----------------------------------------------------------------------
    # 1. Solve pricing equation and build state maps
    # -----------------------------------------------------------------------
    print("\nBuilding state maps ...")
    smap = build_state_maps_dense(params)
    p_dense = smap["p"]
    sigma_S = smap["sigma_S"]
    chi = smap["chi"]
    cs_sigmaS = smap["cs_sigmaS"]

    # sigma_S'(p)
    dsigmaS = cs_sigmaS(p_dense, 1)

    # p*
    idx_star = np.argmax(sigma_S)
    p_star = float(p_dense[idx_star])
    print(f"  p* = {p_star:.4f}")

    # -----------------------------------------------------------------------
    # 2. Theoretical proxy: Coeff(p) = 3*chi(p)*sigma_S'(p)/sigma_S(p)
    # -----------------------------------------------------------------------
    proxy = chi * dsigmaS / sigma_S
    coeff_theory = 3.0 * proxy

    # Zero crossing of proxy
    sign_change_idxs = np.where(np.diff(np.sign(proxy)))[0]
    p_zero = float(p_dense[sign_change_idxs[0]]) if len(sign_change_idxs) > 0 else np.nan
    print(f"  Proxy zero crossing at p_zero = {p_zero:.4f} (expected near p*={p_star:.4f})")

    # -----------------------------------------------------------------------
    # 3. Monte Carlo skewness at different maturities
    # -----------------------------------------------------------------------
    tau_values = [0.0125, 0.025, 0.05, 0.10]
    p0_values = [0.1, 0.3, max(p_star - 0.05, 0.05), p_star, min(p_star + 0.05, 0.95), 0.7, 0.9]
    p0_values = sorted(set([round(p, 3) for p in p0_values]))

    print("\nEstimating skewness across maturities and initial beliefs ...")
    skew_hat = {}  # skew_hat[p0][tau] = skewness estimate
    skew_std = {}  # batch standard deviation

    for p0 in p0_values:
        skew_hat[p0] = {}
        skew_std[p0] = {}
        for tau in tau_values:
            n_steps = max(int(N_STEPS_BASE * tau / 0.10), 32)
            batch_skews = []
            for b in range(N_BATCHES):
                seed_b = SEED_BASE + int(1000 * p0) + int(10000 * tau) + b * 100
                logret, _ = simulate_terminal_log_returns(
                    params, smap, p0, N_PATHS_SKEW // N_BATCHES, n_steps, tau, seed_b
                )
                batch_skews.append(compute_skewness(logret))
            skew_hat[p0][tau] = float(np.mean(batch_skews))
            skew_std[p0][tau] = float(np.std(batch_skews))
        print(f"  p0={p0:.3f}: skew at tau=0.10 = {skew_hat[p0][0.10]:.4f}  "
              f"(theory coeff={float(np.interp(p0, p_dense, coeff_theory)):.4f})")

    # -----------------------------------------------------------------------
    # 4. ATM implied vol skew from option prices
    # -----------------------------------------------------------------------
    print("\nComputing ATM implied vol skew ...")
    h_vals = [0.01, 0.02]
    atm_skew = {}  # atm_skew[p0] = dict of h -> skew_estimate

    tau_atm = 0.10
    n_steps_atm = N_STEPS_BASE

    for p0 in p0_values:
        atm_skew[p0] = {}
        seed_atm = SEED_BASE + int(5000 * p0) + 99
        logret, M = simulate_terminal_log_returns(
            params, smap, p0, N_PATHS_ATM, n_steps_atm, tau_atm, seed_atm
        )
        S_T = np.exp(logret)
        B0T = float(np.mean(M))
        F0T = float(np.mean(M * S_T)) / B0T

        for h in h_vals:
            strikes = F0T * np.array([np.exp(-h), np.exp(h)])
            C0 = np.array([
                float(np.mean(M * np.maximum(S_T - K, 0.0)))
                for K in strikes
            ])
            iv_lo = implied_vol_safe(C0[0], F0T, strikes[0], tau_atm, B0T)
            iv_hi = implied_vol_safe(C0[1], F0T, strikes[1], tau_atm, B0T)
            atm_sk = (iv_hi - iv_lo) / (2.0 * h) if (not np.isnan(iv_lo) and not np.isnan(iv_hi)) else np.nan
            atm_skew[p0][h] = atm_sk
        print(f"  p0={p0:.3f}: ATM skew(h=0.01) = {atm_skew[p0][0.01]*100:.4f}%/unit")

    # -----------------------------------------------------------------------
    # 5. Plots
    # -----------------------------------------------------------------------
    print("\nSaving plots ...")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Figure A: theoretical proxy Coeff(p) vs p
    axes[0].plot(p_dense, coeff_theory, "steelblue", lw=2, label="3·χ·σ_S'/σ_S")
    axes[0].axhline(0, color="gray", ls=":", lw=0.8)
    axes[0].axvline(p_star, color="red", ls="--", lw=1.2, label=f"$p^*$={p_star:.3f}")
    if not np.isnan(p_zero):
        axes[0].axvline(p_zero, color="orange", ls="-.", lw=1.2,
                        label=f"zero @ {p_zero:.3f}")
    axes[0].set_xlabel("Belief $p$")
    axes[0].set_ylabel("Coefficient")
    axes[0].set_title("Short-maturity skewness coefficient $3\\chi\\sigma_S'/\\sigma_S$")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Figure B: skew_hat / sqrt(tau) vs tau for several p0
    colors = plt.cm.tab10(np.linspace(0, 1, len(p0_values)))
    for col, p0 in zip(colors, p0_values):
        x = np.array([np.sqrt(t) for t in tau_values])
        y = np.array([skew_hat[p0][t] for t in tau_values])
        axes[1].plot(x, y, color=col, lw=1.5, marker="o", ms=5, label=f"p0={p0:.2f}")
        # Theoretical linear: coeff * sqrt(tau)
        coeff_p = float(np.interp(p0, p_dense, coeff_theory))
        axes[1].plot(x, coeff_p * x, color=col, lw=0.8, ls="--")
    axes[1].set_xlabel("$\\sqrt{\\tau}$")
    axes[1].set_ylabel("Estimated skewness")
    axes[1].set_title("Skewness $\\hat{\\mathrm{Skew}}$ vs $\\sqrt{\\tau}$")
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].grid(alpha=0.3)

    # Figure C: ATM skew from option prices vs p0
    atm_p0_arr = np.array(p0_values)
    for h in h_vals:
        atm_arr = np.array([atm_skew[p0].get(h, np.nan) for p0 in p0_values])
        mask = ~np.isnan(atm_arr)
        axes[2].plot(atm_p0_arr[mask], atm_arr[mask] * 100, lw=2, marker="o", ms=4,
                     label=f"h={h}")
    # Proxy normalized for shape comparison
    proxy_scaled = proxy / np.max(np.abs(proxy)) * np.nanmax(
        np.abs([atm_skew[p0].get(0.01, 0) for p0 in p0_values if atm_skew[p0].get(0.01) is not None])
    ) * 100
    axes[2].plot(p_dense, proxy_scaled, "k--", lw=1.2, label="proxy (normalized)", alpha=0.6)
    axes[2].axhline(0, color="gray", ls=":", lw=0.8)
    axes[2].axvline(p_star, color="red", ls="--", lw=1.2, label=f"$p^*$={p_star:.3f}")
    axes[2].set_xlabel("Initial belief $p_0$")
    axes[2].set_ylabel("ATM skew (%/unit)")
    axes[2].set_title("ATM implied vol skew vs initial belief")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp6_skewness.png", dpi=150)
    plt.close()
    print("  Saved results/exp6_skewness.png")

    # -----------------------------------------------------------------------
    # 6. Save results
    # -----------------------------------------------------------------------
    results = {
        "calibration": "D",
        "p_star": p_star,
        "p_zero_proxy": p_zero if not np.isnan(p_zero) else None,
        "tau_values": tau_values,
        "p0_values": p0_values,
        "skew_hat": {
            str(p0): {str(t): skew_hat[p0][t] for t in tau_values}
            for p0 in p0_values
        },
        "skew_std": {
            str(p0): {str(t): skew_std[p0][t] for t in tau_values}
            for p0 in p0_values
        },
        "atm_skew_pct": {
            str(p0): {str(h): (atm_skew[p0].get(h, None) * 100
                               if atm_skew[p0].get(h) is not None else None)
                      for h in h_vals}
            for p0 in p0_values
        },
        "theory_coeff_at_p0": {
            str(p0): float(np.interp(p0, p_dense, coeff_theory))
            for p0 in p0_values
        },
    }
    with open(RESULTS_DIR / "exp6_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("  Saved results/exp6_results.json")

    # Append to RESULTS.md
    md_entry = f"""
## Experiment 6: Short-Maturity Skewness Asymptotics (Calibration D)

- p* = {p_star:.4f}
- Proxy zero crossing = {p_zero:.4f} (near p*)

### Skew scaling check: estimated vs theory at tau=0.10
| p0 | Skew_hat | Theory coeff × √τ |
|----|----------|---------------------|
"""
    for p0 in p0_values:
        skew_est = skew_hat[p0][0.10]
        coeff_p = float(np.interp(p0, p_dense, coeff_theory))
        theory_val = coeff_p * np.sqrt(0.10)
        md_entry += f"| {p0:.3f} | {skew_est:.4f} | {theory_val:.4f} |\n"

    md_entry += "\n"
    with open(RESULTS_DIR / "RESULTS.md", "a") as f:
        f.write(md_entry)
    print("  Appended to results/RESULTS.md")
    print("\nExperiment 6 complete.")


if __name__ == "__main__":
    main()
