# Project: Two-State Markovian Equilibrium Pricing Model

## Overview
Numerically solves the Epstein-Zin pricing equation on the belief space p ∈ [0,1]
using `scipy.integrate.solve_bvp`. The transformed PDE is a singular second-order ODE
(alpha vanishes at both endpoints) in the variable Φ = φ^θ.

## Directory layout
```
src/                   Core library modules
  __init__.py
  params.py            ModelParams dataclass + calibration_A/B/C/D factories
  ode_functions.py     All coefficient functions (alpha, beta, c, eta, …)
  transforms.py        Recover φ from Φ; exact affine solution at θ=1
  diagnostics.py       ODE/BC residual evaluation; positivity/bounds/monotonicity checks
  pricing_solver.py    BVP solver (solve_bvp wrapper)

exp/                   Runnable experiment scripts
  exp_1_pricing_solver.py   Calibrations A/B/C; affine benchmark; all diagnostics
  exp_2_shape_analysis.py   Convexity regime across θ; theta sweep; Cal-C robustness

results/               Auto-generated outputs
  RESULTS.md           Summary tables appended by each experiment
  exp1_*.{json,png}    Experiment 1 figures and JSON data
  exp2_*.{json,png}    Experiment 2 figures and JSON data
```

## Key numerical choices
- **Grid**: Cosine-clustered (Chebyshev nodes) on [0,1], n=2000 by default, n=1000 in sweep
- **Initial guess**: Affine θ=1 solution raised to θ: `Φ₀ = (a + b·p)^θ`; constant fallback
- **`solve_bvp` `success=False`**: Normal for this singular BVP class; always validate
  via `ode_residual.relative_sup` (< 1e-10 is excellent), NOT the scipy success flag
- **Large-θ ODE residuals**: Absolute residual scales as Φ ~ φ^θ; use relative_sup
  (= |res|/Φ) as the accuracy metric for θ ≥ 2
- **`check_bounds`**: Returns `applicable=False` when c(p) ≤ 0 anywhere (Cal-C θ=0.5)

## ODE at a glance
```
-α(p)·Φ'' - β(p)·Φ' + c(p)·Φ = θ · Φ^q,    q = 1 - 1/θ

α(p) = (Δg/(√2 σ))² · p²(1-p)²        [singular at 0 and 1]
β(p) = λ₂₁(1-p) - λ₁₂·p + η·p(1-p)
c(p) = κ - (1-γ)·g(p)
κ    = δ·θ + γ(1-γ)σ²/2
η    = (1-γ)·Δg
g(p) = g₂ + p·Δg,   Δg = g₁ - g₂
```

Boundary conditions (regularity at singular endpoints):
```
p=0: -λ₂₁·Φ'(0) + c(0)·Φ(0) = θ·Φ(0)^q
p=1:  λ₁₂·Φ'(1) + c(1)·Φ(1) = θ·Φ(1)^q
```

## Curvature convention
`chord_dev(p) = (φ(p) − chord(p)) / (φ(1) − φ(0))`

Uses STANDARD MATH convention:
- **Convex** (φ'' > 0): φ lies *below* chord → chord_dev < 0
- **Concave** (φ'' < 0): φ lies *above* chord → chord_dev > 0
- **Affine** (φ'' ≈ 0): |chord_dev| < tol

Empirically for Cal-B: convex regime when θ < 1, concave when θ > 1, affine at θ = 1.

## Calibrations
| Name  | θ      | γ    | σ     | Δg   | λ₁₂=λ₂₁ | δ     | Notes |
|-------|--------|------|-------|------|----------|-------|-------|
| A     | 1.0    | 0.8  | 1.25  | 0.25 | 0.04     | 0.025 | EUT; exact affine solution |
| B(θ)  | varies | 0.8  | 1.25  | 0.25 | 0.04     | 0.025 | kappa_B = 0.125+0.025θ property |
| C(θ)  | varies | 0.75 | 0.49  | 0.21 | asym     | 0.049 | c(1)<0 at θ=0.5 (inadmissible) |
| D     | 0.25   | 0.8  | 0.04  | 0.10 | 0.05     | 0.060 | Business cycle |

## Validated results (Exp 1)
- Cal-A: max|φ_num − φ_exact| = 1.78e-15 (machine precision)
- All calibrations: ODE relative sup-norm < 5e-11, positivity=True, monotonicity=True

## Experiment execution
```bash
python exp/exp_1_pricing_solver.py   # ~30s
python exp/exp_2_shape_analysis.py   # ~5 min (50-point sweep)
```
Both append to `results/RESULTS.md` and write JSON + PNG files.

## Common pitfalls
1. Comparing `sol.success` directly — it is always False for singular BVPs here
2. Using absolute ODE residual for large θ — use `relative_sup` instead
3. `check_bounds` raises TypeError if c_min ≤ 0 — fixed to return `applicable=False`
4. Sweep skipping `success=False` solutions — check `Phi > 0` instead
