"""Experiment 3: Physical-measure simulation of beliefs, dividends, stock prices.

Reproduces Figure 1-style dynamics from the paper under Calibration A (theta=1).
Uses the exact affine price-dividend ratio varphi(p) = a + b*p as a benchmark
to validate simulation logic and conditional-mean calculations.
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, "/workspace/project")
from src.params import calibration_A
from src.transforms import compute_affine_exact
from src.ode_functions import delta_g, chi_p

RESULTS_DIR = Path("/workspace/project/results")
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helper: logit transform and its inverse
# ---------------------------------------------------------------------------

def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1.0 - p))


def sigmoid(y: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-y))


# ---------------------------------------------------------------------------
# Logit-SDE drift
# ---------------------------------------------------------------------------

def logit_drift_physical(p: np.ndarray, params) -> np.ndarray:
    """Physical drift of y = logit(p) by Itô's lemma.

    dp = B(p)*dt + chi(p)*dW
    dy = [B(p)/(p*(1-p)) - 0.5*(chi(p)/(p*(1-p)))^2*(1-2p)]*dt + (Delta_g/sigma)*dW

    Returns the dt coefficient (drift).
    """
    Dg = delta_g(params)
    lam12, lam21 = params.lam12, params.lam21
    sigma = params.sigma

    # B(p) = lam21*(1-p) - lam12*p (physical drift, no learning premium here)
    # Note: for physical measure, beta(p) = lam21*(1-p) - lam12*p + eta*p*(1-p)
    # BUT the belief SDE under physical measure is dp = B(p)dt + chi(p)dW
    # where B(p) = lam21*(1-p) - lam12*p  (pure filtering, no premium)
    B = lam21 * (1.0 - p) - lam12 * p
    chi = p * (1.0 - p) * Dg / sigma  # chi(p)
    pq = p * (1.0 - p)  # p*(1-p)

    # Itô correction: d/dp[logit] = 1/(p*(1-p)), d^2/dp^2[logit] = (2p-1)/(p*(1-p))^2
    # drift_y = B/(p*(1-p)) + 0.5*chi^2*(2p-1)/(p*(1-p))^2
    drift_y = B / pq + 0.5 * chi**2 * (2.0 * p - 1.0) / pq**2
    return drift_y


def logit_vol_physical(params) -> float:
    """Diffusion coefficient of y = logit(p): sigma_y = Delta_g/sigma."""
    return delta_g(params) / params.sigma


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate_physical(
    params,
    a: float,
    b: float,
    T: float = 120.0,
    n_steps: int = 4096,
    n_paths: int = 5000,
    p0: float = 0.5,
    seed: int = 42,
) -> dict:
    """Simulate physical-measure paths of (p_t, D_t, Q_t, S_t).

    Parameters
    ----------
    params   : ModelParams (Calibration A, theta=1)
    a, b     : coefficients of exact affine varphi(p) = a + b*p
    T        : horizon (default 120)
    n_steps  : number of Euler-Maruyama time steps
    n_paths  : number of Monte Carlo paths
    p0       : initial belief
    seed     : RNG seed

    Returns
    -------
    dict with arrays: t, p (n_steps+1, n_paths), logD, Q, S
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    sigma_y = logit_vol_physical(params)
    sigma = params.sigma
    Dg = delta_g(params)

    # Allocate arrays
    y = np.full(n_paths, logit(np.float64(p0)))
    logD = np.zeros(n_paths)

    t_arr = np.linspace(0, T, n_steps + 1)
    p_arr = np.zeros((n_steps + 1, n_paths))
    logD_arr = np.zeros((n_steps + 1, n_paths))
    Q_arr = np.zeros((n_steps + 1, n_paths))

    p_arr[0] = p0
    logD_arr[0] = 0.0
    Q_arr[0] = a + b * p0

    for i in range(n_steps):
        Z = rng.standard_normal(n_paths)
        p = sigmoid(y)
        p = np.clip(p, 1e-8, 1.0 - 1e-8)

        # Belief logit step (shared Brownian W)
        drift_y = logit_drift_physical(p, params)
        y = y + drift_y * dt + sigma_y * np.sqrt(dt) * Z

        # Log-dividend step (same Z!)
        gp = params.g2 + p * Dg
        logD = logD + (gp - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z

        p_new = sigmoid(y)
        p_new = np.clip(p_new, 1e-8, 1.0 - 1e-8)

        p_arr[i + 1] = p_new
        logD_arr[i + 1] = logD
        Q_arr[i + 1] = a + b * p_new

    return {
        "t": t_arr,
        "p": p_arr,
        "logD": logD_arr,
        "Q": Q_arr,
    }


def simulate_conditional_mean(
    params,
    a: float,
    b: float,
    p0_list: list,
    T: float = 120.0,
    n_steps: int = 4096,
    n_paths: int = 50_000,
    seed: int = 123,
) -> dict:
    """Estimate E[Q_t | p_0] for multiple initial beliefs over [0, T].

    Records conditional mean at each time step via Monte Carlo.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    sigma_y = logit_vol_physical(params)

    t_arr = np.linspace(0, T, n_steps + 1)
    results = {}

    for p0 in p0_list:
        y = np.full(n_paths, logit(np.float64(p0)))
        # Subsample times for storage (every 16 steps to save memory)
        stride = 16
        n_store = n_steps // stride + 1
        Q_mean = np.zeros(n_store)
        Q_mean[0] = a + b * p0
        store_idx = 0

        for i in range(n_steps):
            Z = rng.standard_normal(n_paths)
            p = sigmoid(y)
            p = np.clip(p, 1e-8, 1.0 - 1e-8)
            drift_y = logit_drift_physical(p, params)
            y = y + drift_y * dt + sigma_y * np.sqrt(dt) * Z

            if (i + 1) % stride == 0:
                store_idx += 1
                p_new = np.clip(sigmoid(y), 1e-8, 1.0 - 1e-8)
                Q_mean[store_idx] = np.mean(a + b * p_new)

        results[float(p0)] = Q_mean

    t_sub = t_arr[::stride]
    if len(t_sub) > n_store:
        t_sub = t_sub[:n_store]
    return {"t": t_sub, "E_Q": results}


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    params = calibration_A()
    a, b = compute_affine_exact(params)
    print(f"Calibration A: theta=1, a={a:.4f}, b={b:.4f}")
    print(f"  varphi(0)={a:.4f}, varphi(1)={a+b:.4f}")

    # -----------------------------------------------------------------------
    # 1. Representative single paths
    # -----------------------------------------------------------------------
    print("\nSimulating representative paths ...")
    sim_single = simulate_physical(
        params, a, b, T=120.0, n_steps=4096, n_paths=1, p0=0.5, seed=42
    )
    t = sim_single["t"]
    p_path = sim_single["p"][:, 0]
    D_path = np.exp(sim_single["logD"][:, 0])
    Q_path = sim_single["Q"][:, 0]
    S_path = D_path * Q_path

    # -----------------------------------------------------------------------
    # 2. Boundedness check over many paths
    # -----------------------------------------------------------------------
    print("Running boundedness check ...")
    sim_many = simulate_physical(
        params, a, b, T=120.0, n_steps=4096, n_paths=2000, p0=0.5, seed=99
    )
    Q_all = sim_many["Q"]
    Q_min_all = float(Q_all.min())
    Q_max_all = float(Q_all.max())
    Q_theory_min = a  # varphi(0) since b>0
    Q_theory_max = a + b  # varphi(1)
    print(f"  Empirical Q range: [{Q_min_all:.4f}, {Q_max_all:.4f}]")
    print(f"  Theoretical Q range: [{Q_theory_min:.4f}, {Q_theory_max:.4f}]")
    assert Q_min_all >= Q_theory_min - 1e-4, "Q below theoretical minimum"
    assert Q_max_all <= Q_theory_max + 1e-4, "Q above theoretical maximum"

    # Long-run mean (last 25% of time, all paths)
    last_quarter = n_steps_check = int(0.75 * sim_many["Q"].shape[0])
    Q_lr_mean = float(sim_many["Q"][last_quarter:].mean())
    print(f"  Long-run mean Q ≈ {Q_lr_mean:.4f} (paper reports ~8.2)")

    # -----------------------------------------------------------------------
    # 3. Conditional mean E[Q_t | p_0]
    # -----------------------------------------------------------------------
    print("Computing conditional means ...")
    p0_list = [0.1, 0.5, 0.9]
    cm = simulate_conditional_mean(
        params, a, b, p0_list, T=120.0, n_steps=4096, n_paths=30_000, seed=42
    )
    t_cm = cm["t"]

    # -----------------------------------------------------------------------
    # 4. Plots
    # -----------------------------------------------------------------------
    print("Saving plots ...")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Figure 1a: belief path
    axes[0, 0].plot(t, p_path, "steelblue", lw=1.0)
    axes[0, 0].set_xlabel("Time")
    axes[0, 0].set_ylabel("Posterior belief $p_t$")
    axes[0, 0].set_title("Belief path (physical measure, Calibration A)")
    axes[0, 0].set_ylim(0, 1)

    # Figure 1b: price-dividend ratio
    axes[0, 1].plot(t, Q_path, "darkorange", lw=1.0)
    axes[0, 1].axhline(Q_theory_min, color="gray", lw=0.8, ls="--", label=f"$\\varphi(0)$={Q_theory_min:.2f}")
    axes[0, 1].axhline(Q_theory_max, color="gray", lw=0.8, ls=":", label=f"$\\varphi(1)$={Q_theory_max:.2f}")
    axes[0, 1].axhline(Q_lr_mean, color="red", lw=0.8, ls="-.", label=f"Long-run mean ≈ {Q_lr_mean:.2f}")
    axes[0, 1].set_xlabel("Time")
    axes[0, 1].set_ylabel("$Q_t = \\varphi(p_t)$")
    axes[0, 1].set_title("Price-dividend ratio (bounded)")
    axes[0, 1].legend(fontsize=8)

    # Figure 1c: stock price path
    axes[1, 0].semilogy(t, S_path, "darkgreen", lw=1.0)
    axes[1, 0].set_xlabel("Time")
    axes[1, 0].set_ylabel("Stock price $S_t$ (log scale)")
    axes[1, 0].set_title("Stock price path")

    # Figure 1d: conditional mean curves
    colors = ["steelblue", "darkorange", "darkgreen"]
    for col, p0 in zip(colors, p0_list):
        label = f"$p_0={p0}$"
        axes[1, 1].plot(t_cm, cm["E_Q"][p0], color=col, lw=1.5, label=label)
    # Theoretical long-run level (stationary mean of affine varphi under physical measure)
    stat_mean_p = params.lam21 / (params.lam12 + params.lam21)
    Q_stationary = a + b * stat_mean_p
    axes[1, 1].axhline(Q_stationary, color="black", lw=0.9, ls="--", label=f"Stationary mean ≈ {Q_stationary:.2f}")
    axes[1, 1].set_xlabel("Time")
    axes[1, 1].set_ylabel("$\\mathbb{E}[Q_t | p_0]$")
    axes[1, 1].set_title("Conditional mean of price-dividend ratio")
    axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_figure1.png", dpi=150)
    plt.close()
    print("  Saved results/exp3_figure1.png")

    # -----------------------------------------------------------------------
    # 5. Save JSON results
    # -----------------------------------------------------------------------
    results = {
        "calibration": "A",
        "theta": 1.0,
        "affine_a": a,
        "affine_b": b,
        "varphi_at_0": a,
        "varphi_at_1": a + b,
        "Q_empirical_min": Q_min_all,
        "Q_empirical_max": Q_max_all,
        "Q_theory_min": Q_theory_min,
        "Q_theory_max": Q_theory_max,
        "Q_longrun_mean": Q_lr_mean,
        "Q_stationary_mean": Q_stationary,
        "paper_reported_longrun": 8.2,
        "stationary_p": stat_mean_p,
        "conditional_means_at_T120": {
            str(p0): float(cm["E_Q"][p0][-1]) for p0 in p0_list
        },
        "boundedness_passed": bool(
            Q_min_all >= Q_theory_min - 1e-4 and Q_max_all <= Q_theory_max + 1e-4
        ),
    }
    with open(RESULTS_DIR / "exp3_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("  Saved results/exp3_results.json")

    # -----------------------------------------------------------------------
    # 6. Append to RESULTS.md
    # -----------------------------------------------------------------------
    md_entry = f"""
## Experiment 3: Physical-Measure Simulation (Calibration A)

| Metric | Value |
|--------|-------|
| Affine coeff a | {a:.4f} |
| Affine coeff b | {b:.4f} |
| φ(0) | {a:.4f} |
| φ(1) | {a+b:.4f} |
| Empirical Q min | {Q_min_all:.4f} |
| Empirical Q max | {Q_max_all:.4f} |
| Long-run mean Q | {Q_lr_mean:.4f} |
| Stationary mean Q | {Q_stationary:.4f} |
| Paper's reported long-run | 8.2 |
| Boundedness passed | {results['boundedness_passed']} |

"""
    with open(RESULTS_DIR / "RESULTS.md", "a") as f:
        f.write(md_entry)
    print("  Appended to results/RESULTS.md")
    print(f"\nExperiment 3 complete. Long-run mean Q = {Q_lr_mean:.4f}")


if __name__ == "__main__":
    main()
