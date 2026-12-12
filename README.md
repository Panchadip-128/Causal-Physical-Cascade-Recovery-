<div align="center">

# CPCR: Causal-Physical Failure Propagation, Deadline-Aware Containment & Recoverability-Verified Recovery for Industrial Machine Networks

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-9%2F9%20Passing%20(0%20Warnings)-brightgreen.svg)](tests/test_cpcr.py)
[![Datasets](https://img.shields.io/badge/Real%20Datasets-UCI%20AI4I%202020%20%7C%20NASA%20C--MAPSS-orange.svg)](data/provenance.json)
[![Significance](https://img.shields.io/badge/Fisher%20Exact-p%20%3C%206%C3%9710%E2%81%BB%C2%B9%C2%B9-success.svg)](results/sota_benchmark_100_real.json)
[![Scorecard](https://img.shields.io/badge/10--Metric%20Scorecard-9%2F10%20Best--in--Class-blueviolet.svg)](FRAMEWORK_EVALUATION_REPORT.md)
[![Latency](https://img.shields.io/badge/Decision%20Latency-119.2%20ms-informational.svg)](results/sota_benchmark_100_real.json)
[![Mode](https://img.shields.io/badge/Safety%20Boundary-Advisory--Only%20(Read--Only)-critical.svg)](#8-safety-boundary-data-governance--honest-limitations)

**An action-conditioned, chance-constrained, graph-mutating, and recoverability-verified decision-support framework that answers the four operational questions industrial fault predictors ignore:**
*(1) How long do I have? (2) What can I still start in time? (3) If I act, what else breaks? (4) If my action under-performs, do I still have a safe way out?*

</div>

---

## Abstract

In physically coupled industrial production networks—linked by material flow, intermediate buffers, conveyors, shared utilities (compressed air, electrical power, cooling), and control interlocks—a localized degradation rarely remains isolated. Existing industrial prognostics, topology-extraction tools, and machine-learning cascade predictors estimate *where* a fault may propagate, but do not verify *when* a specific containment action must begin under execution-delay uncertainty, *how* that action mutates the physical dependency topology, or *whether* an immediately feasible action traps the plant in a non-recoverable dead end if it under-performs.

We introduce **CPCR** (*Causal-Physical Cascade Recovery*), a unified **4-pillar closed-loop advisory framework** integrating:
1. **Conformal Causal-Physical Digital Twin** (telemetry quality gating, calibrated ML degradation/rate inference with finite-sample split-conformal bounds, and mass/utility conservation ensembles);
2. **Chance-Constrained Intervention-Window Calculus** (per-action probabilistic latest-start deadlines over decomposed decision, actuation, and process-response delay distributions);
3. **Time-Expanded Minimum-Cost Cut & Graph-Mutating Counterfactual Engine** (temporal $s\text{--}t$ min-cut candidate derivation, $\text{do}(\text{action})$ edge-activation mutations, and coupled multi-step plan windows); and
4. **Lexicographic Hard-Constraint Gate & Endogenous Recoverability Shield** (verifying that across every credible adverse outcome $s$ of action $a$, shortfall observability precedes a recomputed safe fallback deadline: $t_{\text{detect}}(a, s) \le \text{latest\_start}(f \mid a, s)$).

Evaluated head-to-head against **5 state-of-the-art prior-art architectures** across $N = 100$ completely unseen real industrial fault episodes ($50$ **UCI AI4I 2020** milling failures + $50$ **NASA PCoE C-MAPSS FD001** degraded turbofan trajectories), CPCR reduces hard physical constraint violations from **31%–64%** down to **0.0%** ($p < 6 \times 10^{-11}$ vs. every baseline), eliminates non-recoverable dead ends (**0/100** vs. **29–64/100**), achieves **38.8×–97.1× higher** 10-fault shift survival $S(10)$, delivers **9.0× higher** risk-adjusted net economic value (**+$1,395/episode** vs. **+$155/episode**), and ranks **best-in-class on 9 of 10 evaluation metrics** at **119.2 ms** mean decision latency.

---

## 1. System Architecture (4-Pillar Closed-Loop Framework)

```mermaid
flowchart TB
    P["Industrial Machine Network (100)<br/>Machines, Buffers, Conveyors, Shared Utilities"] --> I["PLC / SCADA Historian & Sensors (102)<br/>Read-Only Telemetry Interface"]
    I --> LA["Layer A: Data Acquisition & Quality (104)<br/>Time-Alignment | Missing / Stale / Skew / Conflict Flags"]
    LA --> LB["Layer B: Typed Time-Dependent Dependency Graph (106)<br/>Material, Utility, Electrical, Control, Sequence, Load Edges<br/>Capacity | Delay Dist. | Activation Condition | Provenance"]
    LA --> LC
    LB --> LC["Layer C: Hybrid Causal-Physical Propagator (108)<br/>ML Degradation + Split-Conformal Bounds + Conservation Ensembles<br/>Output: Propagation Path & T_cross Distribution"]

    LC --> LD["Layer D: Chance-Constrained Window Calculator (110)<br/>latest_start(a; eps) = Q_eps(T_cross - D(a) - m(a)) - q_conf"]
    LC --> LE["Layer E: Candidate & Time-Expanded Min-Cut Generator (112)<br/>Approved Catalogue + Temporal s-t Cut + Coupled Plans"]
    LE --> LD

    LD --> LF["Layer F: Graph-Mutating Counterfactual Evaluator (114)<br/>do(action) Edge Activation/Deactivation<br/>Nominal + Adverse-Outcome Trajectories"]
    LE --> LF

    LF --> LG["Layer G: Lexicographic Hard Gate & Recoverability Shield (116)<br/>1) Trajectory P(Hard Viol) <= alpha<br/>2) For all adverse s: t_detect(a,s) <= latest_start(f | a,s) & Safe Post-Fallback"]

    LG --> LH["Layer H: Safety-First Ranking & Advisory Operator HMI (118)<br/>Deadlines | Secondary Effects | Verified Fallback | Rejection Reasons<br/>(Advisory Only — Zero Direct PLC Actuation)"]

    LH -.-> MI["Module I: Change-Controlled Delay Learner (120)<br/>EWMA Update from Approved Logs (Hard Limits Untouched)"]
    MI -.-> LD
    LH -.-> MJ["Module J: Shadow-Mode Conformal Calibrator (122)<br/>Finite-Sample Residual Calibration Without Actuation"]
    MJ -.-> LC
```

### Endogenous Recoverability & Abstention Decision Gate

```mermaid
flowchart LR
    S0["Telemetry &<br/>Graph State"] --> C1{"Confidence<br/>>= Threshold?"}
    C1 -- "No (Missing/Stale/Conflict)" --> AB["ABSTAIN / ESCALATE<br/>Pre-Approved Safe-State"]
    C1 -- "Yes" --> C2["Compute Candidate<br/>latest_start(a; eps)"]
    C2 --> C3{"Window Open &<br/>P(Hard Viol) <= alpha?"}
    C3 -- "No" --> RJ["REJECT CANDIDATE<br/>Log Explicit Physical Reason"]
    C3 -- "Yes (Immediately Feasible)" --> C4["Simulate Adverse Outcomes s<br/>(Partial Effect / Delayed Stab.)"]
    C4 --> C5{"For ALL s:<br/>t_detect(a,s) <= latest_start(f|a,s)<br/>& Post-Fallback Safe?"}
    C5 -- "No (Dead-End Trap)" --> RJ
    C5 -- "Yes (Recoverability-Verified)" --> RK["ADMIT & RANK<br/>Lexicographic Safety-First HMI"]
```

### Real-Time End-to-End Inference Sequence

```mermaid
sequenceDiagram
    participant SCADA as PLC / SCADA Historian
    participant ML as ML + Split-Conformal Estimator
    participant PROP as Hybrid Conservation Propagator
    participant GATE as Counterfactual & Recoverability Gate
    participant HMI as Operator Advisory HMI

    SCADA->>ML: Live sensor vector (Temp, RPM, Torque, Tool Wear / RUL)
    Note over ML: ~12–14 ms inference
    ML->>PROP: P(fault), inferred rate mu_hat, 95% conformal bound sigma_conf
    Note over PROP: Monte Carlo conservation rollouts
    PROP->>GATE: T_cross distribution, propagation path, temporal min-cut
    Note over GATE: Graph-mutating do(action) + adverse fallback checks (~105–240 ms)
    GATE->>HMI: Ranked admissible actions + deadlines + verified fallback + rejection reasons
```

---

## 2. Formal Mathematical Formulation

### 2.1 Typed Time-Dependent Dependency Graph
A plant is represented as a time-varying attributed directed multigraph:
$$\mathcal{G}_t = \big(\mathcal{V}_M \cup \mathcal{V}_B \cup \mathcal{V}_U \cup \mathcal{V}_C,\; \mathcal{E}_t\big)$$
where nodes represent machines ($\mathcal{V}_M$), buffers ($\mathcal{V}_B$), shared utilities ($\mathcal{V}_U$), and control interlocks ($\mathcal{V}_C$). Each edge $e = (u, v, \tau_e) \in \mathcal{E}_t$ carries a dependency type $\tau_e \in \{\text{material}, \text{utility}, \text{electrical}, \text{control}, \text{sequence}, \text{load\_transfer}\}$, transfer capacity $C_e$, probabilistic transport delay distribution $\Delta_e$, provenance/confidence $c_e \in [0,1]$, and a dynamic activation predicate $\psi_e(\text{config}, a) \in \{0,1\}$.

### 2.2 Chance-Constrained Action-Specific Intervention Window
Let $T_{\text{cross}} = \min_{c \in \mathcal{C}_{\text{rel}}} T_{\text{cross}}(c)$ be the earliest random time at which any relevant downstream hard constraint is crossed under no-action propagation, and let $D(a) = D_{\text{dec}}(a) + D_{\text{act}}(a) + D_{\text{resp}}(a)$ be the convolved execution-delay random variable of candidate action $a$. For configured risk tolerance $\varepsilon \in (0, 1)$, safety margin $m(a)$, and shadow-mode split-conformal offset $q_{\text{conf}}(\varepsilon)$:
$$\text{latest\_start}(a; \varepsilon) = \max \Big\{ t : \mathbb{P}\big(t + D(a) + m(a) \le T_{\text{cross}}\big) \ge 1 - \varepsilon \Big\} - q_{\text{conf}}(\varepsilon)$$
Equivalently, $\text{latest\_start}(a; \varepsilon) = \text{Quantile}_{\varepsilon}\!\big(T_{\text{cross}} - D(a) - m(a)\big) - q_{\text{conf}}(\varepsilon)$.

### 2.3 Time-Expanded Minimum-Cost Cut Candidate Derivation
We construct a time-expanded flow network $\mathcal{G}_T$ replicating $\mathcal{V}$ across discrete layers $k \in \{0, \dots, H\}$ with persistence arcs $(v, k) \to (v, k+1)$ and delayed dependency arcs $(u, k) \to (v, k + \lceil \mathbb{E}[\Delta_e]/\Delta t \rceil)$ weighted by capacity $C_e$. Solving the minimum $s\text{--}t$ cut separating $(v_{\text{init}}, 0)$ from $\{(v, k) : v \in \mathcal{V}_{\text{threat}},\, k \le H\}$ identifies minimal cascade-breaking bottlenecks mapped to plant-approved actions.

### 2.4 Graph-Mutating Counterfactuals & Endogenous Recoverability Invariant
For candidate $a$, the counterfactual operator $\text{do}(a)$ mutates both node set-points and edge activation predicates $\psi_e(\cdot, a)$, generating nominal ensemble $\mathcal{T}_0(a)$ and adverse-outcome ensembles $\{\mathcal{T}_s(a)\}_{s \in \mathcal{S}(a)}$ (partial effectiveness or delayed stabilisation). Action $a$ is **admissible** if and only if:
1. **Window Open:** $\text{latest\_start}(a; \varepsilon) \ge 0$ with adequate telemetry/graph confidence;
2. **Trajectory-Wide Hard Feasibility:** $\mathbb{P}_{\mathcal{T}_0(a)}\!\left(\exists\, t \in [0, H],\; c \in \mathcal{C}_{\text{hard}} : g_c(x_t) > \bar{g}_c\right) \le \alpha$;
3. **Endogenous Adverse-Outcome Recoverability:** For every adverse scenario $s \in \mathcal{S}(a)$, there exists at least one plant-approved fallback action $f \in \mathcal{F}(a)$ such that:
$$t_{\text{detect}}(a, s) \le \text{latest\_start}(f \mid a, s) \quad \wedge \quad \mathbb{P}_{\mathcal{T}_{\text{post}}(f \mid a, s)}\!\big(\text{hard violation}\big) \le \alpha$$

### 2.5 Exponential Multi-Event Shift Survival
Across $K$ independent industrial fault events in a shift or production week, zero-cascade plant survival compounds multiplicatively:
$$S(K) = (1 - p_{\text{fail}})^K$$
Thus reducing per-incident hard-violation probability from $p_{\text{fail}} = 0.31$ (SOTA RTA Shielding) to $p_{\text{fail}} \le 0.005$ (CPCR conservative Laplace bound on $0/100$ violations) yields an **exponential separation** in multi-event operational reliability.

---

## 3. Experimental Showcase & Visual Results

### 3.1 Multi-Dimensional 10-Metric Capability Envelope & Economic Impact
Evaluated across $N = 100$ completely unseen real industrial fault episodes ($50$ UCI AI4I 2020 + $50$ NASA C-MAPSS FD001): **7 Clear Wins, 2 Ties at 100%, 1 Intentional Safety Trade-Off (9/10 Best-in-Class)**.

<p align="center">
  <img src="results/figures/fig9_multimetric_radar_and_scorecard.png" alt="CPCR 8-Axis Capability Radar and Net Economic Value Scorecard" width="96%"/>
</p>

### 3.2 6-Way State-of-the-Art Prior-Art Benchmark & Exponential Shift Survival

<p align="center">
  <img src="results/figures/fig7_sota_head_to_head_100_real.png" alt="6-Way SOTA Head-to-Head Benchmark on 100 Real Industrial Episodes" width="92%"/>
</p>

<p align="center">
  <img src="results/figures/fig8_exponential_shift_survival.png" alt="Exponential Multi-Event Shift Survival Curve S(K)" width="84%"/>
</p>

| System (Prior-Art Equivalent) | Hard Safety (95% CI Viol.) | AI4I Viol. (/50) | NASA Viol. (/50) | Dead Ends (/100) | 10-Fault Survival $S(10)$ | Net Econ. Value ($/ep) | Tail Risk $\text{CVaR}_{95}$ (↓) | Explainability | Latency (ms) | Fisher $p$ vs. CPCR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1:** Reactive SCADA/PLC (90% Trip) | 36.0% (54.2–72.7%) | 39 | 25 | 64 | 0.0% | `-$2,660` | 14.0 | 20% | 0.0 | $2.33 \times 10^{-26}$ |
| **S2:** Static Fault Graph (PARC/Novity) | 0.0% (96.3–100%) | 50 | 50 | 56 | 0.0% | `-$2,620` | 10.0 | 40% | 0.0 | $2.21 \times 10^{-59}$ |
| **S3:** Cascade + Point-Est (IBM-Style) | 48.0% (42.3–61.5%) | 27 | 25 | 35 | 0.1% | `-$796` | 10.0 | 40% | 58.7 | $4.87 \times 10^{-20}$ |
| **S4:** Det. Digital Twin / N-1 (`G05B`) | 63.0% (28.2–46.8%) | 21 | 16 | 35 | 1.0% | `-$235` | 10.0 | 60% | 59.2 | $2.39 \times 10^{-13}$ |
| **S5:** Runtime Assurance (RTA Shield) | 69.0% (22.8–40.6%) | 17 | 14 | 29 | 2.4% | `+$155` | 10.0 | 40% | 60.8 | $5.90 \times 10^{-11}$ |
| **S6: CPCR Framework (Ours)** | **100.0% (0.0–3.7%)** | **0** | **0** | **0** | **95.2% cons.** | **`+$1,395`** | **6.0** | **100%** | **119.2** | — |

### 3.3 Real-World Dataset ML Detection & Split-Conformal Calibration

<p align="center">
  <img src="results/figures/fig5_real_data_ml_and_conformal.png" alt="UCI AI4I 2020 ROC Curve and Split-Conformal Coverage" width="92%"/>
</p>

| Dataset & Strict Leakage-Free Split | Detection / Prognostic Metrics (Held-Out Test) | Rate MAE | Target $1-\varepsilon$ | Empirical Test Coverage |
| :--- | :--- | :---: | :---: | :---: |
| **UCI AI4I 2020** (`6k` train / `2k` cal / `2k` test) | Precision **0.964**, Recall **0.779**, F1 **0.862**, FAR **0.10%** (vs. 11.23% threshold), ROC-AUC **0.9824**, PR-AUC **0.9008** | `0.1178 u/min` | 99% / 95% / 90% / 80% | **98.95% / 95.20% / 90.30% / 80.90%** |
| **NASA PCoE C-MAPSS FD001** (`80` train / `20` cal / `100` unseen test engines) | RUL RMSE **17.63 cycles**, RUL MAE **12.63 cycles** | `0.2102 u/min` | 95% ($\varepsilon=0.05$) | **96.00%** |

### 3.4 Worked Production-Line Verification & Adverse-Outcome Recoverability

<p align="center">
  <img src="results/figures/fig1_worked_example_windows.png" alt="Action-Specific Chance-Constrained Intervention Windows" width="84%"/>
</p>

<p align="center">
  <img src="results/figures/fig2_recoverability_comparison.png" alt="Adverse-Outcome Recoverability Trajectories" width="84%"/>
</p>

| Candidate Action | Latest Start (95%) | Immediate Feasible | Adverse Scenario & Fallback Check | Decision |
| :--- | :---: | :---: | :--- | :---: |
| **Slow M1 (10 → 8 u/min)** | `4.50 min` (Open) | **Pass** ($P_{\text{viol}}=0.047$) | Half-effect (9 u/min): $t_{\text{detect}}=5.50\text{ m} \le 11.55\text{ m}$ (+6.05 m margin) | **ACCEPT (#1)** |
| **Controlled Hold M1 (≤ 2 min)** | `7.30 min` (Open) | **Pass** ($P_{\text{viol}}=0.000$) | Terminal approved safe fallback + rate-matched staged restart | **ACCEPT (#2 Fallback)** |
| **Alternate Route C2 (2.6 u/min)** | `0.00 min` (Urgent) | **Pass** ($M3=7.8/8.0$, $\text{Air}=82\%$) | Delayed C2 (+3 m): $t_{\text{detect}}=10.00\text{ m} > 7.30\text{ m}$ (-2.70 m missed) | **REJECT (Non-Recoverable)** |

---

## 4. Scalability & Live Inference Benchmarks

- **Multi-Stage Line Scalability:** `4 stations` (8 nodes) → `287 ms`; `8 stations` (16 nodes) → `1.28 s`; `12 stations` (24 nodes) → `2.84 s`.
- **Live End-to-End Inference (`run_live_inference.py`):**
  - Unseen `HDF` (`UDI=4597`): $P(\text{fault})=0.975$ (`12.1 ms` ML) → CPCR (`254.2 ms`) recommends `ACT_SLOW_M1` (`latest_start=5.76 min`, recoverable), rejects `ACT_ALT_ROUTE_C2` (`t_detect=10.00 > 8.60 min`).
  - Unseen `PWF` (`UDI=3929`): $P(\text{fault})=0.968$ (`14.3 ms` ML) → rejects `ACT_ALT_ROUTE_C2` on `C_AIR_MAX` shared-utility overload + non-recoverability → escalates to `SAFE_STATE`.
  - Unseen `HEALTHY` (`UDI=7767`): $P(\text{fault})=0.001$ (`13.9 ms` ML) → `NORMAL_OPERATION`.

---

## 5. Repository Structure

```text
PT-DEC/
├── src/cpcr/
│   ├── schema.py                      # Layer B: Typed time-dependent dependency graph (Table 3)
│   ├── ingestion.py                   # Layer A: Telemetry alignment, quality flags & abstention
│   ├── propagator.py                  # Layer C: Vectorized causal-physical conservation ensembles
│   ├── deadlines.py                   # Layer D: Chance-constrained latest_start(a; eps)
│   ├── cut_generator.py               # Layer E: Time-expanded min-cut & compound plan builder
│   ├── counterfactual.py              # Layers F-G: Graph-mutating do(action), hard gate & recoverability
│   ├── engine.py                      # Layer H + Modules I-J: 9-step cycle, delay learner, shadow calibrator
│   ├── scenarios.py                   # Worked example, 50-scenario suite, 4/8/12-station lines
│   ├── real_data_pipeline.py          # UCI AI4I 2020 ML + split-conformal pipeline
│   └── cmapss_pipeline.py             # NASA C-MAPSS FD001 rolling-window RUL + conformal pipeline
├── tests/test_cpcr.py                 # 9 claim-level unit & integration tests (0 warnings)
├── data/
│   ├── provenance.json                # SHA-256 hashes, licenses, governance boundary
│   └── raw/{ai4i2020.csv, cmapss/}    # Real public datasets
├── results/
│   ├── figures/fig1..fig9_*.png       # 9 analytical & benchmark figures
│   ├── patent_drawings/FIG1..FIG4.png # 4 formal 300-DPI B&W patent sheets (Rule 15 / 37 CFR 1.84)
│   ├── models/cpcr_real_data_model.pkl
│   └── *.json                         # Machine-readable validation, SOTA & scorecard outputs
├── run_worked_example.py              # Exact Section 10 analytical + stochastic verification
├── run_validation_suite.py            # 9-stage validation (Stages A-I) & ablations
├── run_real_data_validation.py        # UCI AI4I 2020 training, conformal calibration & cascade test
├── run_live_inference.py              # End-to-end live telemetry inference demo
├── run_sota_benchmark.py              # 6-way SOTA benchmark across N=100 real episodes
├── run_multimetric_evaluation.py      # 10-metric scorecard & 8-axis radar chart
├── generate_patent_drawings.py        # 300-DPI B&W patent drawing generator
├── build_patent_specification_docx.py # Form 2 Complete Patent Specification builder
├── FRAMEWORK_EVALUATION_REPORT.md     # 4-pillar architecture & 10-metric scorecard report
├── PATENT_NOVELTY_AND_FILING_REPORT.md# Prior-art matrix, G05B OEM stress test & Sec. 3(k) strategy
└── PROJECT_COMPLETE_CHRONICLE_AND_TECHNICAL_DOSSIER.md
```

---

## 6. Reproducibility & Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# 1. Run full claim-verification test suite (9/9 tests, 0 warnings)
python -m pytest -v tests/test_cpcr.py

# 2. Reproduce Section 10 worked example (analytical + stochastic Monte Carlo)
python run_worked_example.py

# 3. Run 9-stage synthetic validation & component ablations (Stages A-I)
python run_validation_suite.py

# 4. Run real UCI AI4I 2020 training, split-conformal calibration & cascade benchmark
python run_real_data_validation.py

# 5. Run live end-to-end inference demo on unseen real sensor telemetry
python run_live_inference.py

# 6. Run 6-way SOTA benchmark across N=100 real episodes (AI4I 2020 + NASA C-MAPSS)
python run_sota_benchmark.py

# 7. Run 10-metric multi-dimensional scorecard & generate radar plot
python run_multimetric_evaluation.py
```

---

## 7. Prior-Art Positioning

| Capability | `US20260106802A1` (IBM/RPI) | `EP3945386A1` / `EP3951533B1` (PARC/Novity) | OEM Digital Twin (`G05B 23/02`) | RTA / Safe-RL Shielding | **CPCR (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Typed time-dependent material + utility graph | Partial | Partial | Partial | No | **Yes** |
| Per-action chance-constrained deadline (`latest_start(a; ε)`) | No | No | No | No | **Yes** |
| Time-expanded minimum-cost cut candidate derivation | No | No | No | No | **Yes** |
| Graph-mutating counterfactuals (`do(action)`) + coupled windows | No | No | Partial | No | **Yes** |
| **Endogenous adverse-outcome recoverability** ($t_{\text{detect}} \le \text{latest\_start}(f \mid a,s)$) | No | No | No | Reactive only | **Yes** |
| Shadow-mode conformal calibration + auditable HMI explanations | No | Partial | Partial | No | **Yes** |

---

## 8. Safety Boundary, Data Governance & Honest Limitations

1. **Advisory-Only Control Boundary:** The system interfaces read-only with PLC/SCADA historians and outputs explainable recommendations on an operator HMI. It issues **zero** direct machine-control commands; closed-loop actuation would require plant-specific HAZOP/SIL certification and cybersecurity gating.
2. **Strict Data Provenance Separation:** Real sensor telemetry, degradation trajectories, and failure labels are sourced exclusively from **UCI AI4I 2020** (DOI `10.24432/C5HS5C`, CC BY 4.0) and **NASA PCoE C-MAPSS FD001** (verified by SHA-256 in `data/provenance.json`). Multi-machine buffer/utility topology and counterfactual action outcomes are evaluated in the documented connected-factory simulator.
3. **Transparent Trade-Offs:** CPCR intentionally sacrifices raw unpenalized throughput on unsafe diversion routes (`M10`) to guarantee zero hard physical violations (`M1`) and maximize risk-adjusted net economic value (`M6`: `+$1,395/ep` vs. `+$155/ep`). Guarantees hold within the calibrated conformal envelope and approved fallback set; unobservable stochastic faults (e.g., AI4I `TWF UDI=8200`) and out-of-envelope telemetry are transparently logged and routed to abstention/safe-state escalation.

---

## 9. Citation & Intellectual Property Notice

```bibtex
@misc{cpcr2026,
  title  = {CPCR: Causal-Physical Failure Propagation, Deadline-Aware Containment and Recoverability-Verified Recovery for Industrial Machine Networks},
  author = {Panchadip},
  year   = {2026},
  note   = {Patent Pending — Reference Implementation and Multi-Dataset Validation Suite}
}
```

> **Confidentiality / IP Notice:** Keep repository visibility set to **Private** until patent priority filing is officially recorded.
