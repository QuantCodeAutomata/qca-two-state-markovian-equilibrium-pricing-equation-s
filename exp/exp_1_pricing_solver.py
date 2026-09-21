"""Experiment 1: Solve and validate the two-state Markovian pricing equation.

Runs calibrations A, B, C; benchmarks theta=1 against the exact affine solution;
validates positivity, bounds, monotonicity, and ODE residuals; produces figures.

Run as:
    python exp/exp_1_pricing_solver.py
"""

import sys
import os
import json

sys.path.insert(0, "/workspace/project")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.params import calibration_A, calibration_B, calibration_C
from src.ode_functions import eta
from src.pricing_solver import solve_pricing_equation
from src.transforms import compute_affine_exact, recover_varphi
from src.diagnostics import compute_residuals_summary

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

RESULTS_DIR = "/workspace/project/results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _solve_and_transform(params, label=""):
    """Solve the pricing equation and recover varphi. Print progress."""
    print(f"  Solving {label} (theta={params.theta:.4g}) ...", end=" ", flush=True)
    sol = solve_pricing_equation(params)
    tr = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta)
    print(f"success={sol['success']}")
    return sol, tr


def _run_diagnostics(sol, tr, params, label):
    """Run full diagnostics, print summary, and return dict."""
    summary = compute_residuals_summary(sol, tr, params)
    ode_sup = summary["ode_residual"]["sup_norm"]
    ode_rel = summary["ode_residual"]["relative_sup"]
    bc_l = summary["bc_residuals"]["res_left"]
    bc_r = summary["bc_residuals"]["res_right"]
    pos_ok = summary["positivity"]["ok"]
    mono_ok = summary["monotonicity"]["ok"]
    print(
        f"    [{label}] ode_abs={ode_sup:.2e}  ode_rel={ode_rel:.2e}"
        f"  bc=({bc_l:.2e},{bc_r:.2e})  pos={pos_ok}  mono={mono_ok}"
    )
    return summary


# ---------------------------------------------------------------------------
# Section 1: Calibration A — benchmark against exact affine at theta=1
# ---------------------------------------------------------------------------

def run_calibration_A():
    print("\n=== Calibration A (theta=1, exact benchmark) ===")
    params = calibration_A()
    sol, tr = _solve_and_transform(params, "Cal-A")

    p_grid = sol["p_grid"]
    varphi_num = tr["varphi"]

    # Exact affine
    a, b = compute_affine_exact(params)
    varphi_exact = a + b * p_grid
    err = np.abs(varphi_num - varphi_exact)
    max_err = float(np.max(err))
    print(f"  Exact affine: a={a:.6f}, b={b:.6f}")
    print(f"  Max |varphi_num - varphi_exact| = {max_err:.2e}")
    assert max_err < 1e-5, f"Affine benchmark failed: max_err={max_err:.2e}"
    print("  ✓ Affine benchmark passed (< 1e-5)")

    summary = _run_diagnostics(sol, tr, params, "Cal-A")
    return {
        "a": a, "b": b,
        "max_affine_error": max_err,
        "diagnostics": summary,
        "p_grid": p_grid.tolist(),
        "varphi": varphi_num.tolist(),
        "varphi_exact": varphi_exact.tolist(),
    }


# ---------------------------------------------------------------------------
# Section 2: Calibration B across theta values
# ---------------------------------------------------------------------------

def run_calibration_B(thetas=(0.25, 1.0, 10.0)):
    print("\n=== Calibration B (varying theta) ===")
    results = {}
    sols = {}

    for theta in thetas:
        params = calibration_B(theta)
        label = f"Cal-B(theta={theta})"
        sol, tr = _solve_and_transform(params, label)
        summary = _run_diagnostics(sol, tr, params, label)
        results[str(theta)] = {
            "theta": theta,
            "diagnostics": summary,
            "varphi": tr["varphi"].tolist(),
            "p_grid": sol["p_grid"].tolist(),
        }
        sols[theta] = (sol, tr, params)

    return results, sols


# ---------------------------------------------------------------------------
# Section 3: Calibration C across theta values
# ---------------------------------------------------------------------------

def run_calibration_C(thetas=(0.5, 1.0, 2.0)):
    print("\n=== Calibration C (varying theta) ===")
    results = {}
    sols = {}

    for theta in thetas:
        params = calibration_C(theta)
        label = f"Cal-C(theta={theta})"
        sol, tr = _solve_and_transform(params, label)
        summary = _run_diagnostics(sol, tr, params, label)
        results[str(theta)] = {
            "theta": theta,
            "diagnostics": summary,
            "varphi": tr["varphi"].tolist(),
            "p_grid": sol["p_grid"].tolist(),
        }
        sols[theta] = (sol, tr, params)

    return results, sols


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _figure_affine_benchmark(res_A):
    """Figure: numerical vs exact affine for Calibration A."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    p = np.array(res_A["p_grid"])
    varphi_num = np.array(res_A["varphi"])
    varphi_exact = np.array(res_A["varphi_exact"])

    ax = axes[0]
    ax.plot(p, varphi_exact, "k-", lw=2.5, label=r"Exact affine $\varphi$")
    ax.plot(p, varphi_num, "r--", lw=1.5, label="Numerical BVP")
    ax.set_xlabel(r"Belief $p$")
    ax.set_ylabel(r"$\varphi(p)$")
    ax.set_title("Calibration A — Affine Benchmark (θ=1)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    err = np.abs(varphi_num - varphi_exact)
    ax.semilogy(p, err + 1e-16)
    ax.set_xlabel(r"Belief $p$")
    ax.set_ylabel(r"$|\varphi_{\rm num} - \varphi_{\rm exact}|$")
    ax.set_title(f"Pointwise Error (max={res_A['max_affine_error']:.2e})")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp1_affine_benchmark.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _figure_varphi_calB(sols_B, thetas=(0.25, 1.0, 10.0)):
    """Figure: varphi(p) for Calibration B at several theta."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["steelblue", "black", "firebrick"]

    for theta, color in zip(thetas, colors):
        sol, tr, params = sols_B[theta]
        p = sol["p_grid"]
        ax.plot(p, tr["varphi"], color=color, lw=2, label=rf"$\theta={theta}$")

    ax.set_xlabel(r"Belief $p$")
    ax.set_ylabel(r"$\varphi(p)$")
    ax.set_title("Calibration B — Pricing Function across θ")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp1_calB_varphi.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _figure_varphi_calC(sols_C, thetas=(0.5, 1.0, 2.0)):
    """Figure: varphi(p) for Calibration C at several theta."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["steelblue", "black", "firebrick"]

    for theta, color in zip(thetas, colors):
        sol, tr, params = sols_C[theta]
        p = sol["p_grid"]
        ax.plot(p, tr["varphi"], color=color, lw=2, label=rf"$\theta={theta}$")

    ax.set_xlabel(r"Belief $p$")
    ax.set_ylabel(r"$\varphi(p)$")
    ax.set_title("Calibration C — Pricing Function across θ")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp1_calC_varphi.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _figure_all_calibrations(res_A, sols_B, sols_C):
    """Figure: all calibrations on a single normalised plot."""
    fig, ax = plt.subplots(figsize=(8, 5))

    # Cal A
    p_A = np.array(res_A["p_grid"])
    phi_A = np.array(res_A["varphi"])
    phi_A_norm = (phi_A - phi_A[0]) / (phi_A[-1] - phi_A[0])
    ax.plot(p_A, phi_A_norm, "k-", lw=2, label="Cal-A (θ=1)")

    # Cal B
    b_styles = {"0.25": ("steelblue", "--"), "1.0": ("steelblue", "-"), "10.0": ("steelblue", ":")}
    for theta in (0.25, 1.0, 10.0):
        sol, tr, params = sols_B[theta]
        p = sol["p_grid"]
        phi = tr["varphi"]
        phi_n = (phi - phi[0]) / (phi[-1] - phi[0])
        color, ls = b_styles[str(theta)]
        ax.plot(p, phi_n, color=color, ls=ls, lw=1.8, label=rf"Cal-B θ={theta}")

    # Cal C
    c_styles = {"0.5": ("firebrick", "--"), "1.0": ("firebrick", "-"), "2.0": ("firebrick", ":")}
    for theta in (0.5, 1.0, 2.0):
        sol, tr, params = sols_C[theta]
        p = sol["p_grid"]
        phi = tr["varphi"]
        phi_n = (phi - phi[0]) / (phi[-1] - phi[0])
        color, ls = c_styles[str(theta)]
        ax.plot(p, phi_n, color=color, ls=ls, lw=1.8, label=rf"Cal-C θ={theta}")

    ax.set_xlabel(r"Belief $p$")
    ax.set_ylabel(r"$\varphi_{\rm norm}(p)$")
    ax.set_title("Normalised Pricing Function — All Calibrations")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp1_all_calibrations.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def _save_results(res_A, res_B, res_C):
    output = {
        "experiment": "exp_1_pricing_solver",
        "calibration_A": {
            "max_affine_error": res_A["max_affine_error"],
            "a": res_A["a"],
            "b": res_A["b"],
        },
        "calibration_B": {
            theta_str: {
                "theta": v["theta"],
                "ode_residual_abs_sup": v["diagnostics"]["ode_residual"]["sup_norm"],
                "ode_residual_rel_sup": v["diagnostics"]["ode_residual"]["relative_sup"],
                "bc_left": v["diagnostics"]["bc_residuals"]["res_left"],
                "bc_right": v["diagnostics"]["bc_residuals"]["res_right"],
                "positivity_ok": v["diagnostics"]["positivity"]["ok"],
                "monotonicity_ok": v["diagnostics"]["monotonicity"]["ok"],
            }
            for theta_str, v in res_B.items()
        },
        "calibration_C": {
            theta_str: {
                "theta": v["theta"],
                "ode_residual_abs_sup": v["diagnostics"]["ode_residual"]["sup_norm"],
                "ode_residual_rel_sup": v["diagnostics"]["ode_residual"]["relative_sup"],
                "bc_left": v["diagnostics"]["bc_residuals"]["res_left"],
                "bc_right": v["diagnostics"]["bc_residuals"]["res_right"],
                "positivity_ok": v["diagnostics"]["positivity"]["ok"],
                "monotonicity_ok": v["diagnostics"]["monotonicity"]["ok"],
            }
            for theta_str, v in res_C.items()
        },
    }

    json_path = os.path.join(RESULTS_DIR, "exp1_results.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved {json_path}")

    md_path = os.path.join(RESULTS_DIR, "RESULTS.md")
    with open(md_path, "a") as f:
        f.write("\n## Experiment 1: Pricing Solver Validation\n\n")
        f.write(f"**Calibration A** max affine error: `{res_A['max_affine_error']:.2e}`\n\n")

        f.write("**Calibration B** ODE residuals:\n\n")
        f.write("| theta | ODE abs sup | ODE rel sup | BC left | BC right | pos | mono |\n")
        f.write("|-------|-------------|-------------|---------|----------|-----|------|\n")
        for theta_str, v in res_B.items():
            d = v["diagnostics"]
            f.write(
                f"| {v['theta']} "
                f"| {d['ode_residual']['sup_norm']:.2e} "
                f"| {d['ode_residual']['relative_sup']:.2e} "
                f"| {d['bc_residuals']['res_left']:.2e} "
                f"| {d['bc_residuals']['res_right']:.2e} "
                f"| {d['positivity']['ok']} "
                f"| {d['monotonicity']['ok']} |\n"
            )

        f.write("\n**Calibration C** ODE residuals:\n\n")
        f.write("| theta | ODE abs sup | ODE rel sup | BC left | BC right | pos | mono |\n")
        f.write("|-------|-------------|-------------|---------|----------|-----|------|\n")
        for theta_str, v in res_C.items():
            d = v["diagnostics"]
            f.write(
                f"| {v['theta']} "
                f"| {d['ode_residual']['sup_norm']:.2e} "
                f"| {d['ode_residual']['relative_sup']:.2e} "
                f"| {d['bc_residuals']['res_left']:.2e} "
                f"| {d['bc_residuals']['res_right']:.2e} "
                f"| {d['positivity']['ok']} "
                f"| {d['monotonicity']['ok']} |\n"
            )
    print(f"  Appended to {md_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Experiment 1: Pricing Solver Validation")
    print("=" * 60)

    res_A = run_calibration_A()
    res_B, sols_B = run_calibration_B(thetas=(0.25, 1.0, 10.0))
    res_C, sols_C = run_calibration_C(thetas=(0.5, 1.0, 2.0))

    print("\n=== Saving figures ===")
    _figure_affine_benchmark(res_A)
    _figure_varphi_calB(sols_B, thetas=(0.25, 1.0, 10.0))
    _figure_varphi_calC(sols_C, thetas=(0.5, 1.0, 2.0))
    _figure_all_calibrations(res_A, sols_B, sols_C)

    print("\n=== Saving results ===")
    _save_results(res_A, res_B, res_C)

    print("\n=== Experiment 1 complete ===")


if __name__ == "__main__":
    main()
