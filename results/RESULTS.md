
## Experiment 1: Pricing Solver Validation

**Calibration A** max affine error: `1.78e-15`

**Calibration B** ODE residuals:

| theta | ODE abs sup | ODE rel sup | BC left | BC right | pos | mono |
|-------|-------------|-------------|---------|----------|-----|------|
| 0.25 | 2.43e-12 | 1.93e-12 | 5.92e-12 | -9.55e-14 | True | True |
| 1.0 | 1.73e-11 | 2.11e-12 | 8.60e-12 | 3.26e-12 | True | True |
| 10.0 | 1.92e+03 | 4.90e-12 | 2.23e+03 | -4.09e+03 | True | True |

**Calibration C** ODE residuals:

| theta | ODE abs sup | ODE rel sup | BC left | BC right | pos | mono |
|-------|-------------|-------------|---------|----------|-----|------|
| 0.5 | 1.06e-10 | 1.92e-11 | 1.42e-11 | -4.86e-11 | True | True |
| 1.0 | 1.44e-10 | 5.70e-12 | 9.60e-11 | -2.06e-11 | True | True |
| 2.0 | 6.76e-09 | 1.31e-11 | -6.32e-09 | 4.04e-09 | True | True |

## Experiment 2: Shape Analysis

### Calibration B — Shape Regimes

| theta | regime | max chord dev | min m_theta |
|-------|--------|---------------|-------------|
| 0.25 | convex | 0.0000 | 0.5337 |
| 1.0 | affine | 0.0000 | 0.1700 |
| 10.0 | concave | 0.0550 | 0.0772 |

### Calibration C — Robustness

| theta | regime | prim_ok | max chord dev |
|-------|--------|---------|---------------|
| 0.5 | convex | False | 0.0000 |
| 1.0 | affine | True | 0.0000 |
| 2.0 | concave | True | 0.0232 |

## Experiment 3: Physical-Measure Simulation (Calibration A)

| Metric | Value |
|--------|-------|
| Affine coeff a | 7.2000 |
| Affine coeff b | 2.0000 |
| φ(0) | 7.2000 |
| φ(1) | 9.2000 |
| Empirical Q min | 7.4071 |
| Empirical Q max | 8.9997 |
| Long-run mean Q | 8.2033 |
| Stationary mean Q | 8.2000 |
| Paper's reported long-run | 8.2 |
| Boundedness passed | True |


## Experiment 4: State-Dependent Maps (Calibration D)

| Quantity | Computed | Paper |
|----------|----------|-------|
| min c(p) | 0.005128 | ~0.005128 |
| sigma_S min | 4.00% | ~4% |
| sigma_S max | 35.63% | ~35.6% |
| p* (argmax sigma_S) | 0.4855 | ~0.486 |
| r_f min | 1.17% | ~1.17% |
| r_f max | 6.92% | ~6.92% |


## Experiment 5: Risk-Neutral Option Pricing (Calibration D)

- τ = 0.1, N_paths = 65,536, N_steps = 512
- p* = 0.4854

### Implied vol smile slopes (positive = upward, negative = downward)
| p0 | slope |
|----|-------|
| 0.100 | 15.467% |
| 0.300 | 9.080% |
| 0.485 | 0.492% |
| 0.700 | -9.083% |
| 0.900 | -9.780% |

### Risk reversals at k̂=0.07
- p0=0.05: 8.291%
- p0=0.10: 9.977%
- p0=0.20: 8.517%
- p0=0.30: 5.786%
- p0=0.40: 2.891%
- p0=0.49: 0.300%
- p0=0.55: -1.709%
- p0=0.70: -6.186%
- p0=0.80: -8.769%
- p0=0.90: -9.986%
- p0=0.95: -7.938%


## Experiment 6: Short-Maturity Skewness Asymptotics (Calibration D)

- p* = 0.4854
- Proxy zero crossing = 0.4854 (near p*)

### Skew scaling check: estimated vs theory at tau=0.10
| p0 | Skew_hat | Theory coeff × √τ |
|----|----------|---------------------|
| 0.100 | 1.3270 | 1.4035 |
| 0.300 | 0.6149 | 0.7764 |
| 0.435 | 0.2139 | 0.2133 |
| 0.485 | 0.0619 | 0.0022 |
| 0.535 | -0.0878 | -0.2075 |
| 0.700 | -0.6133 | -0.8702 |
| 0.900 | -1.3660 | -1.4028 |


## Experiment 7: PDE Benchmark (Calibration D, τ=0.10) [Optional]

Note: Simplified operator-splitting PDE (Nx=80, Np=50, Nt=80).

### ATM Implied Volatility (PDE)
| p0 | ATM IV (PDE) |
|----|--------------|
| 0.1 | nan |
| 0.3 | nan |
| 0.5 | nan |
| 0.7 | nan |
| 0.9 | nan |


## Experiment 7: PDE Benchmark (Calibration D, τ=0.10) [Optional]

Note: Simplified operator-splitting PDE (Nx=80, Np=50, Nt=80).

### ATM Implied Volatility (PDE)
| p0 | ATM IV (PDE) |
|----|--------------|
| 0.1 | 15.58% |
| 0.3 | 30.35% |
| 0.5 | 35.14% |
| 0.7 | 29.86% |
| 0.9 | 14.94% |


## Experiment 7: PDE Benchmark (Calibration D, τ=0.10) [Optional]

Note: Operator-splitting PDE (CN in X, explicit in p and cross term).
Grid: Nx=120, Np=50, Nt=120.

### ATM Implied Volatility (PDE)
| p0 | ATM IV (PDE) |
|----|--------------|
| 0.1 | 15.58% |
| 0.3 | 30.35% |
| 0.5 | 35.14% |
| 0.7 | 29.86% |
| 0.9 | 14.94% |

