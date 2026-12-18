# Data-Driven Delay Control & Lean 4 Verification

**Direct data-driven stability analysis and $H_\infty$ controller synthesis for continuous-time time-delay systems using convex SDP benchmarks and machine-checked Lean 4 proofs.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Lean 4](https://img.shields.io/badge/Formal%20Verification-Lean%204-5C2D91)](https://lean-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](./LICENSE)

---

## Overview

This repository implements convex SDP synthesis and verification pipelines for **continuous-time time-delay systems** learned directly from noisy trajectory data, paired with a 6-module **Lean 4** formal proof suite:
- Compares Jensen, Bernstein polynomial, and finite-interval GKYP/Bézier–Legendre SDP relaxations across noiseless, noisy, batch-reactor, and dual-delay benchmarks,
- Automatically audits feasibility certificates (`max_lmi_eig < 0`, `min_pd_eig > 0`, and 200-point pointwise dissipation checks),
- Includes standalone Lean 4 modules (`lean/DataDrivenDelayControl/`) checking key polynomial, ellipsoid, and convex synthesis lemmas.

---

## Benchmark Highlights & Visual Results

![Framework Overview](assets/fig_framework_overview.png)

| Benchmark 1: Sensor Noise Robustness | Benchmark 2: Monte Carlo Comparison |
| :---: | :---: |
| ![Sensor Noise](assets/fig_bench1_sensor_noise.png) | ![Berberich MC](assets/fig_bench2_berberich_mc.png) |

| Benchmark 3: Batch Reactor Control | Benchmark 4: Dual Distinct Delays |
| :---: | :---: |
| ![Batch Reactor](assets/fig_bench3_batch_reactor.png) | ![Dual Delay](assets/fig_bench4_dual_delay.png) |

### Verified Maximum Allowable Delay Bounds (`Benchmark 1`, `μ = 0.1`)

| SDP Method | Verified Delay Bound $\bar{h}$ | Decision Variables | Solve Time | Certificate Status |
| :--- | :---: | :---: | :---: | :---: |
| Jensen (`p = 0`) | `3.6580` | `60` | `2.06 s` | Optimal & Verified |
| Bernstein (`p = 2`) | `4.8682` | `576` | `28.21 s` | Optimal & Verified |
| Bernstein (`p = 3`) | `4.9517` | `948` | — | Optimal & Verified |
| **GKYP / Bézier–Legendre (`p = 2`)** | **`4.9812`** | `1,632` | `74.89 s` | **Optimal & Verified** |

---

## Repository Structure

```text
data-driven-delay-control/
├── src/
│   ├── run_all_experiments.py              # Full SDP benchmark suite
│   ├── run_final_verified_suite.py         # End-to-end verification & certificate audit
│   ├── verify_corollary2_distinct_delays.py# Dual distinct delay verification script
│   ├── generate_all_figures.py             # Reproduces figures 1-5
│   ├── verified_results.json               # Machine-readable verified benchmark metrics
│   └── benchmark4_dual_delay.json
├── lean/                                   # Machine-checked Lean 4 proof package
│   ├── DataDrivenDelayControl.lean
│   └── DataDrivenDelayControl/*.lean
├── assets/                                 # High-resolution benchmark figures
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/kucukdemiral/data-driven-delay-control.git
cd data-driven-delay-control
pip install -r requirements.txt

# Run verified SDP benchmark & figure generation
python src/run_final_verified_suite.py
python src/verify_corollary2_distinct_delays.py
python src/generate_all_figures.py

# Build Lean 4 formal proofs (requires Lean 4 / Lake)
cd lean && lake build
```

---

## License

MIT License — see [LICENSE](./LICENSE).
