# CPCR: Causal-Physical Failure Propagation, Deadline-Aware Containment, and Recoverability-Verified Recovery System

Complete reference implementation, claim-verification test suite, and 9-stage experimental validation benchmark for the Invention Disclosure:

> *Causal-Physical Failure Propagation, Deadline-Aware Containment and Recoverability-Verified Recovery System for Industrial Machine Networks*

## Architecture Mapping (Layers A–H & Modules I–J)

| Layer / Module | Source File | Technical Elements Covered |
| :--- | :--- | :--- |
| **Layer A** (Data Acquisition & Quality) | `src/cpcr/ingestion.py` | Time-alignment, missing/stale/clock-skew/conflict flags, confidence scoring & abstention (Table 9, Claim 14) |
| **Layer B** (Typed Dependency Graph) | `src/cpcr/schema.py` | `MachineNode`, `BufferNode`, `UtilityNode`, `ControlNode`, typed `DependencyEdge` with capacity, delay distributions, activation conditions, provenance (Table 3, Claim 4) |
| **Layer C** (Hybrid Causal-Physical Propagator) | `src/cpcr/propagator.py` | Material conservation, conveyor lags, buffer overflow/starvation, shared utility limits, Monte Carlo trajectory ensembles & `T_cross` distributions (Claim 1, 10) |
| **Layer D** (Probabilistic Deadlines) | `src/cpcr/deadlines.py` | Chance-constrained `latest_start(a; eps)` across earliest relevant downstream limit, Open/Urgent/Expired status (Element 1 & 4, Claims 1, 6, 7) |
| **Layer E** (Time-Expanded Cut & Plans) | `src/cpcr/cut_generator.py` | Time-expanded minimum-cost s-t cut candidate derivation (`structure_derived=True`) + compound plan builder (Element 7, Claims 8, 9) |
| **Layers F & G** (Counterfactuals & Gates) | `src/cpcr/counterfactual.py` | Graph-mutating counterfactuals (`do(action)`), trajectory-wide hard-constraint gate, adverse-outcome recoverability check (`t_detect <= latest_start(f|a,s)`), coupled-window compound plan evaluation (Elements 2, 3, 5, 6, Claims 1, 8, 10–13) |
| **Layer H & Modules I–J** (Engine, Learning, Calibration) | `src/cpcr/engine.py` | 9-step decision cycle, lexicographic safety-first ranking, advisory-only explanation, change-controlled delay learning (Module I), shadow-mode conformal calibration (Module J) (Claims 2, 5, 6, 15, 16) |
| **Synthetic Factory & Worked Example** | `src/cpcr/scenarios.py` | Exact Section 10 worked example + 50-scenario benchmark + multi-stage 4/8/12-station lines |

## Quick Start

```powershell
# 1. Run claim-verification test suite (Claims 1-16)
python -m pytest -v tests/test_cpcr.py

# 2. Run Section 10 worked example (exact analytical + stochastic Monte Carlo)
python run_worked_example.py

# 3. Run full 9-stage validation suite (Stages A-I, baselines, ablations, patent figures)
python run_validation_suite.py
```

## Outputs

- `results/worked_example_results.json` — Exact Section 10 verification & stochastic Monte Carlo output
- `results/validation_results.json` — Quantitative metrics across Stages A–I, baselines, ablations, and scalability
- `results/figures/` — Patent-ready figures (intervention windows, recoverability trajectories, ablation bar chart, deadline calibration curve)
- `PATENT_NOVELTY_AND_FILING_REPORT.md` — Comprehensive prior-art analysis, claim-by-claim novelty chart, Section 3(k) / 101 technical-effect analysis, and filing recommendations
