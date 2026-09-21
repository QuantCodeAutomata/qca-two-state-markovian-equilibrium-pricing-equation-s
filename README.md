# Two-State Markovian Equilibrium Pricing — Lucas Tree with Epstein-Zin Utility

Reproduces the core computational and analytical results of a hidden-regime Lucas-tree model
where agents have Epstein-Zin preferences and learn about the state from observed dividends.

## Repository Structure

```
.
├── src/                     # Core library modules
│   ├── params.py            # Parameter dataclasses (Calibrations A–D)
│   ├── ode_functions.py     # α, β, c, A, χ, Δg and admissibility checks
│   ├── pricing_solver.py    # BVP solver for Φ = φ^θ (scipy.integrate.solve_bvp)
│   ├── transforms.py        # φ, φ′, φ″ via cubic-spline transforms
│   └── diagnostics.py       # Residuals, bounds, monotonicity, affine benchmark
│
├── exp/                     # Experiment entry-points
│   ├── exp_1_pricing_solver.py      # BVP solver + θ=1 affine benchmark
│   ├── exp_2_shape_analysis.py      # Curvature / monotonicity across θ
│   ├── exp_3_simulation.py          # Physical-measure simulation (log-Euler)
│   ├── exp_4_state_maps.py          # σ_S(p), r_f(p), λ(p), B̃(p) state maps
│   ├── exp_5_option_pricing.py      # Risk-neutral MC option pricing + IV smiles
│   ├── exp_6_skewness.py            # Short-maturity skewness asymptotics
│   └── exp_7_pde_benchmark.py       # Optional PDE cross-validation benchmark
│
├── tests/                   # pytest unit + integration tests (76 tests)
├── data/                    # Placeholder for any auxiliary data
├── results/                 # Plots (.png), metrics (.json), RESULTS.md
└── RESULTS.md               # Redirects to results/RESULTS.md
```

## Calibrations

| Label | θ | γ | σ | g¹ | g² | λ¹² | λ²¹ | δ |
|-------|---|---|---|----|----|-----|-----|---|
| A | 1 | 0.80 | 1.25 | 0.25 | 0 | 0.04 | 0.04 | 0.025 |
| B | {0.25,1,10} | 0.80 | 1.25 | 0.25 | 0 | 0.04 | 0.04 | 0.025 |
| C | varies | 0.75 | 0.49 | 0.21 | 0 | 0.052 | 0.059 | 0.049 |
| D | 0.25 | 0.80 | 0.04 | 0.05 | −0.05 | 0.05 | 0.05 | 0.06 |

## Running the Experiments

```bash
# All at once (slowest: exp_5 Monte Carlo ~10 min)
for i in 1 2 3 4 5 6 7; do python exp/exp_${i}*.py; done

# Individual
python exp/exp_1_pricing_solver.py
python exp/exp_2_shape_analysis.py
python exp/exp_3_simulation.py
python exp/exp_4_state_maps.py
python exp/exp_5_option_pricing.py
python exp/exp_6_skewness.py
python exp/exp_7_pde_benchmark.py   # optional cross-validation
```

## Running Tests

```bash
python -m pytest tests/ -v
```

All 76 tests pass.

## Key Results

See [`results/RESULTS.md`](results/RESULTS.md) for tables, diagnostic figures, and
experiment summaries.

Highlights:
- **Exp 1**: θ=1 affine benchmark matches closed-form with max absolute error < 1 × 10⁻⁸
- **Exp 2**: φ convex for θ<1, affine at θ=1, concave for θ>1 (chord deviation confirms)
- **Exp 3**: Q_t bounded in ~[7.2, 9.2] under Calibration A, long-run mean ≈ 8.2
- **Exp 4**: σ_S peaks at p*≈0.486 with σ_S(p*)≈35.6%; r_f range ≈ [1.17%, 6.92%]
- **Exp 5**: Smiles upward-sloping at low p₀, hump-shaped near p*, downward at high p₀
- **Exp 6**: Risk-neutral skew scales ∝ √τ and changes sign near p*
- **Exp 7**: PDE ATM IVs match MC within ~1–2 pp at τ=0.10 (Nx=120, Np=50, Nt=120)

## Dependencies

```
numpy>=1.26
scipy>=1.14
matplotlib
pandas
```

No external data sources are required.  All inputs are synthetic and fully parameter-driven.
