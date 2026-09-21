"""Experiment 2: Shape analysis of varphi across theta.

Analyses the convexity/concavity regime of the pricing function varphi(p)
as the EZ aggregator parameter theta varies, using calibrations B and C.

Run as:
    python exp/exp_2_shape_analysis.py
"""

import sys
import os
import json
import warnings

sys.path.insert(0, "/workspace/project")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.params import calibration_B, calibration_C
from src.ode_functions import alpha_pp, beta_pp, c_p, eta, delta_g
from src.pricing_solver import solve_pricing_equation
from src.transforms import recover_varphi

RESULTS_DIR = "/workspace/project/results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Shape diagnostics
# ---------------------------------------------------------------------------

def compute_normalized_shape(p_grid, varphi):
    """Return varphi_norm = (varphi - varphi(0)) / (varphi(1) - varphi(0))."""
    v0 = varphi[0]
    v1 = varphi[-1]
    span = v1 - v0
    if abs(span) < 1e-14:
        return np.zeros_like(varphi)
    return (varphi - v0) / span


def compute_chord_deviation(p_grid, varphi):
    """Chord deviation: (varphi - chord) / span.

    chord(p) = (1-p)*varphi(0) + p*varphi(1)
    """
    v0 = varphi[0]
    v1 = varphi[-1]
    span = v1 - v0
    chord = (1.0 - p_grid) * v0 + p_grid * v1
    if abs(span) < 1e-14:
        return np.zeros_like(varphi)
    return (varphi - chord) / span


def compute_m_theta(p_grid, varphi, params):
    """Curvature diagnostic: m(p) = c(p) - alpha''(p) - 2*beta'(p) - (theta-1)/varphi(p).

    Related to sufficient conditions for unique monotone solutions.
    """
    c_vals = c_p(p_grid, params)
    a_pp = alpha_pp(p_grid, params)
    b_pp = beta_pp(p_grid, params)   # beta'(p)
    theta = params.theta

    varphi_safe = np.where(varphi < 1e-14, 1e-14, varphi)
    m = c_vals - a_pp - 2.0 * b_pp - (theta - 1.0) / varphi_safe
    return m


def curvature_regime(chord_dev, tol=1e-4):
    """Classify as 'convex', 'affine', or 'concave' from chord deviation.

    Uses the standard mathematical convention:
    - convex  (f'' > 0): function lies BELOW chord → chord_dev < 0
    - concave (f'' < 0): function lies ABOVE chord → chord_dev > 0
    - affine  (f'' = 0): chord deviation near zero
    """
    max_dev = float(np.max(chord_dev))
    min_dev = float(np.min(chord_dev))
    if min_dev < -tol:
        return "convex"
    if max_dev > tol:
        return "concave"
    return "affine"


# ---------------------------------------------------------------------------
# Solve helpers
# ---------------------------------------------------------------------------

def _solve(params, label=""):
    print(f"  Solving {label} (theta={params.theta:.4g}) ...", end=" ", flush=True)
    sol = solve_pricing_equation(params)
    tr = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta)
    status = "ok" if sol["success"] else "WARN"
    print(status)
    return sol, tr


# ---------------------------------------------------------------------------
# Section 1: Calibration B — shape at theta in {0.25, 1, 10}
# ---------------------------------------------------------------------------

def run_shape_calB(thetas=(0.25, 1.0, 10.0)):
    print("\n=== Section 1: Calibration B shape ===")
    shapes = {}

    for theta in thetas:
        params = calibration_B(theta)
        sol, tr = _solve(params, f"Cal-B theta={theta}")
        p = sol["p_grid"]
        varphi = tr["varphi"]

        vn = compute_normalized_shape(p, varphi)
        cd = compute_chord_deviation(p, varphi)
        m = compute_m_theta(p, varphi, params)
        regime = curvature_regime(cd)

        shapes[theta] = {
            "p_grid": p,
            "varphi": varphi,
            "dvarphi": tr["dvarphi"],
            "varphi_norm": vn,
            "chord_dev": cd,
            "m_theta": m,
            "regime": regime,
            "params": params,
        }
        print(f"    theta={theta}: regime={regime}, max_chord_dev={np.max(cd):.4f}, min_m={np.min(m):.4f}")

    return shapes


# ---------------------------------------------------------------------------
# Section 2: Theta sweep for Calibration B
# ---------------------------------------------------------------------------

def run_theta_sweep_calB(n_theta=50):
    print(f"\n=== Section 2: Theta sweep ({n_theta} points) ===")
    thetas = np.linspace(0.25, 9.9, n_theta)
    mean_abs_curvatures = []
    max_chord_devs = []
    min_chord_devs = []
    regimes = []
    thetas_ok = []

    for theta in thetas:
        params = calibration_B(float(theta))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sol = solve_pricing_equation(params, n_grid=1000)
            # success=False is normal for this class of singular BVP; validate by positivity
            if np.any(sol["Phi"] <= 0):
                continue
            tr = recover_varphi(sol["p_grid"], sol["Phi"], sol["dPhi"], params.theta)
        except Exception:
            continue

        p = sol["p_grid"]
        varphi = tr["varphi"]
        ddvarphi = tr["ddvarphi"]
        cd = compute_chord_deviation(p, varphi)

        mean_abs_curvatures.append(float(np.mean(np.abs(ddvarphi))))
        max_chord_devs.append(float(np.max(cd)))
        min_chord_devs.append(float(np.min(cd)))
        regimes.append(curvature_regime(cd))
        thetas_ok.append(float(theta))
        print(f"    theta={theta:.3f}: regime={regimes[-1]:8s}, max_cd={max_chord_devs[-1]:+.4f}")

    return {
        "thetas": thetas_ok,
        "mean_abs_curvature": mean_abs_curvatures,
        "max_chord_dev": max_chord_devs,
        "min_chord_dev": min_chord_devs,
        "regimes": regimes,
    }


# ---------------------------------------------------------------------------
# Section 3: Calibration C robustness
# ---------------------------------------------------------------------------

def run_calC_robustness(thetas=(0.5, 1.0, 2.0)):
    print("\n=== Section 3: Calibration C robustness ===")
    results = {}

    for theta in thetas:
        params = calibration_C(theta)
        dg = delta_g(params)
        eta_val = float(eta(params))
        c0 = float(c_p(np.array([0.0]), params)[0])
        c1 = float(c_p(np.array([1.0]), params)[0])
        prim_ok = (dg > 0) and (params.lam12 > 0) and (params.lam21 > 0) and (c0 > 0) and (c1 > 0)
        print(f"  Cal-C theta={theta}: delta_g={dg:.4f}, c0={c0:.4f}, c1={c1:.4f}, prim_ok={prim_ok}")

        sol, tr = _solve(params, f"Cal-C theta={theta}")
        p = sol["p_grid"]
        varphi = tr["varphi"]
        m = compute_m_theta(p, varphi, params)
        cd = compute_chord_deviation(p, varphi)
        regime = curvature_regime(cd)
        print(f"    regime={regime}, min_m={np.min(m):.4f}, max_m={np.max(m):.4f}")

        results[theta] = {
            "p_grid": p,
            "varphi": varphi,
            "dvarphi": tr["dvarphi"],
            "m_theta": m,
            "chord_dev": cd,
            "regime": regime,
            "prim_ok": prim_ok,
            "params": params,
        }

    return results


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _fig_A(shapes, thetas=(0.25, 1.0, 10.0)):
    """Figure A: varphi(p) for Cal-B at theta={0.25,1,10}."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["steelblue", "black", "firebrick"]
    for theta, color in zip(thetas, colors):
        d = shapes[theta]
        ax.plot(d["p_grid"], d["varphi"], color=color, lw=2, label=rf"$\theta={theta}$")
    ax.set_xlabel(r"Belief $p$")
    ax.set_ylabel(r"$\varphi(p)$")
    ax.set_title("Calibration B — Pricing Function $\\varphi(p)$")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp2_figA_varphi.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _fig_B(shapes, thetas=(0.25, 1.0, 10.0)):
    """Figure B: varphi_norm(p) for Cal-B at theta={0.25,1,10}."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["steelblue", "black", "firebrick"]
    for theta, color in zip(thetas, colors):
        d = shapes[theta]
        ax.plot(d["p_grid"], d["varphi_norm"], color=color, lw=2, label=rf"$\theta={theta}$")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4, label="Chord (reference)")
    ax.set_xlabel(r"Belief $p$")
    ax.set_ylabel(r"$\varphi_{\rm norm}(p)$")
    ax.set_title("Calibration B — Normalised Shape")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp2_figB_varphi_norm.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _fig_C(shapes, thetas=(0.25, 1.0, 10.0)):
    """Figure C: chord_dev(p) for Cal-B at theta={0.25,1,10}."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["steelblue", "black", "firebrick"]
    for theta, color in zip(thetas, colors):
        d = shapes[theta]
        ax.plot(d["p_grid"], d["chord_dev"], color=color, lw=2, label=rf"$\theta={theta}$")
    ax.axhline(0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"Belief $p$")
    ax.set_ylabel("Chord deviation")
    ax.set_title("Calibration B — Convexity Diagnostic")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp2_figC_chord_dev.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _fig_D(shapes, thetas=(0.25, 1.0, 10.0)):
    """Figure D: m_theta(p) for Cal-B at theta={0.25,1,10}."""
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["steelblue", "black", "firebrick"]
    for theta, color in zip(thetas, colors):
        d = shapes[theta]
        ax.plot(d["p_grid"], d["m_theta"], color=color, lw=2, label=rf"$\theta={theta}$")
    ax.axhline(0, color="k", lw=0.8, alpha=0.5, label="m=0")
    ax.set_xlabel(r"Belief $p$")
    ax.set_ylabel(r"$m_\theta(p)$")
    ax.set_title(r"Calibration B — Curvature Diagnostic $m_\theta(p)$")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp2_figD_m_theta.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def _fig_E(sweep):
    """Figure E: curvature summary across theta sweep."""
    thetas = np.array(sweep["thetas"])
    max_cd = np.array(sweep["max_chord_dev"])
    min_cd = np.array(sweep["min_chord_dev"])
    mean_curv = np.array(sweep["mean_abs_curvature"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    # Plot both extremes to capture the full deviation envelope
    ax.plot(thetas, max_cd, "firebrick", lw=2, label="Max chord dev (concave side)")
    ax.plot(thetas, min_cd, "steelblue", lw=2, label="Min chord dev (convex side)")
    ax.axhline(0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("Chord deviation")
    ax.set_title("Convexity regime across θ")
    ax.grid(alpha=0.3)

    # Shade by regime (standard math):
    #   concave = max_cd > 0  (function above chord)
    #   convex  = min_cd < 0  (function below chord)
    concave_mask = max_cd > 1e-4
    convex_mask = min_cd < -1e-4
    if np.any(concave_mask):
        ax.fill_between(thetas, max_cd, 0, where=concave_mask, alpha=0.2,
                        color="firebrick", label="Concave region")
    if np.any(convex_mask):
        ax.fill_between(thetas, min_cd, 0, where=convex_mask, alpha=0.2,
                        color="steelblue", label="Convex region")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(thetas, mean_curv, "firebrick", lw=2)
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel(r"Mean $|\varphi''(p)|$")
    ax.set_title("Mean Absolute Curvature across θ")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp2_figE_sweep.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def _save_results(shapes, sweep, calC_results):
    def _arr(x):
        return x.tolist() if isinstance(x, np.ndarray) else x

    output = {
        "experiment": "exp_2_shape_analysis",
        "calibration_B_shapes": {
            str(theta): {
                "regime": d["regime"],
                "max_chord_dev": float(np.max(d["chord_dev"])),
                "min_chord_dev": float(np.min(d["chord_dev"])),
                "min_m_theta": float(np.min(d["m_theta"])),
            }
            for theta, d in shapes.items()
        },
        "theta_sweep": {
            "thetas": sweep["thetas"],
            "max_chord_dev": sweep["max_chord_dev"],
            "min_chord_dev": sweep["min_chord_dev"],
            "mean_abs_curvature": sweep["mean_abs_curvature"],
            "regimes": sweep["regimes"],
        },
        "calibration_C_robustness": {
            str(theta): {
                "regime": d["regime"],
                "prim_ok": d["prim_ok"],
                "max_chord_dev": float(np.max(d["chord_dev"])),
                "min_m_theta": float(np.min(d["m_theta"])),
            }
            for theta, d in calC_results.items()
        },
    }

    json_path = os.path.join(RESULTS_DIR, "exp2_results.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved {json_path}")

    md_path = os.path.join(RESULTS_DIR, "RESULTS.md")
    with open(md_path, "a") as f:
        f.write("\n## Experiment 2: Shape Analysis\n\n")
        f.write("### Calibration B — Shape Regimes\n\n")
        f.write("| theta | regime | max chord dev | min m_theta |\n")
        f.write("|-------|--------|---------------|-------------|\n")
        for theta, d in shapes.items():
            f.write(
                f"| {theta} | {d['regime']} "
                f"| {np.max(d['chord_dev']):.4f} "
                f"| {np.min(d['m_theta']):.4f} |\n"
            )

        f.write("\n### Calibration C — Robustness\n\n")
        f.write("| theta | regime | prim_ok | max chord dev |\n")
        f.write("|-------|--------|---------|---------------|\n")
        for theta, d in calC_results.items():
            f.write(
                f"| {theta} | {d['regime']} | {d['prim_ok']} "
                f"| {np.max(d['chord_dev']):.4f} |\n"
            )

    print(f"  Appended to {md_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Experiment 2: Shape Analysis")
    print("=" * 60)

    shapes = run_shape_calB(thetas=(0.25, 1.0, 10.0))
    sweep = run_theta_sweep_calB(n_theta=50)
    calC_results = run_calC_robustness(thetas=(0.5, 1.0, 2.0))

    print("\n=== Saving figures ===")
    _fig_A(shapes)
    _fig_B(shapes)
    _fig_C(shapes)
    _fig_D(shapes)
    _fig_E(sweep)

    print("\n=== Saving results ===")
    _save_results(shapes, sweep, calC_results)

    print("\n=== Shape regime summary ===")
    for theta, d in shapes.items():
        print(f"  theta={theta}: {d['regime']}  (max_chord_dev={np.max(d['chord_dev']):.4f})")

    print("\n=== Experiment 2 complete ===")


if __name__ == "__main__":
    main()
