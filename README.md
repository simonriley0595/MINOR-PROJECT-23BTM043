# PEPSO MATLAB Code Package
## Pitbull-Enhanced Particle Swarm Optimization
### Nirma University — 23btm043@nirmauni.ac.in

---

## File Structure

```
PEPSO/
├── PEPSO_main.m              ← Entry point: run a single scenario
├── PEPSO.m                   ← Core algorithm (Algorithm 1 from paper)
├── spherical_to_cartesian.m  ← Eq. 7–9 + full cost function (Eq. 2–6)
├── utils.m                   ← Lévy flight (Eq. 14–15), DEM/obstacle
│                                generation, 3-D visualisation
├── comparison_algorithms.m   ← All 10 comparison algorithms
│                                (SPSO, Classic PSO, θ-PSO, QPSO,
│                                 GWO, iGWO, GJO, DE, ABC, GA)
├── PEPSO_benchmark.m         ← Reproduces Tables II, III, IV
│                                (11 alg × 8 scenarios × 30 runs)
├── PEPSO_CEC2017.m           ← Reproduces Table V (CEC2017 D=30)
├── PEPSO_ablation.m          ← Reproduces Table VI (ablation)
└── README.md                 ← This file
```

---

## Quick Start

```matlab
% 1. Add folder to path
addpath(genpath('PEPSO'))

% 2. Run single scenario (fastest)
PEPSO_main          % edit scenario = 1..8 and n_waypoints = 12 or 22

% 3. Full benchmark (30 runs × 11 algorithms × 8 scenarios)
PEPSO_benchmark

% 4. CEC2017 validation
PEPSO_CEC2017

% 5. Ablation study (Table VI)
PEPSO_ablation
```

---

## Algorithm Parameters (§V-B)

| Parameter | Value | Description |
|-----------|-------|-------------|
| N | 500 | Swarm size |
| K | 200 | Max iterations |
| w_max | 0.9 | Inertia upper bound |
| w_min | 0.4 | Inertia lower bound |
| η₁, η₂ | 1.5 | Cognitive / social weights |
| η₃ | 0.5 | Archive attractor weight (P4) |
| τ | 15 | Particle stagnation threshold (P3) |
| τ_g | 25 | Global stagnation threshold (P4) |
| κ | 10 | Elite archive size (P4) |
| α | 0.01 | Lévy step scale (P3) |
| λ | 1.5 | Lévy tail exponent (P3) |

---

## Four Enhancement Mechanisms

| Code | Name | Equation |
|------|------|----------|
| P1 | Opposition-Based Pack Init | Eq. 11 |
| P2 | Sinusoidal Adaptive Inertia | Eq. 12 |
| P3 | Lévy Flight Escape | Eq. 13–15 |
| P4 | Elite Memory Archive | Eq. 16–17 |

---

## Notes

- **DEM data**: `generate_DEM()` produces a synthetic terrain.
  For exact paper reproduction, replace it with the Christmas Island
  LiDAR DEM at 1 m resolution (§V-A).

- **CEC2017**: `CEC2017_func()` uses simplified analytic forms.
  For exact reproduction, use the official MATLAB package from:
  https://github.com/P-N-Suganthan/CEC2017-BoundContrained

- **SPSO source**: Original spherical encoding from Phung & Ha [1]:
  https://github.com/duongpm/SPSO

- **Statistical tests**: `PEPSO_benchmark.m` calls MATLAB's
  `signrank()` (Wilcoxon) and `friedman()`. Requires Statistics
  and Machine Learning Toolbox.

---

## Requirements
- MATLAB R2020b or later
- Statistics and Machine Learning Toolbox (for `signrank`, `friedman`)
- No other toolboxes required
