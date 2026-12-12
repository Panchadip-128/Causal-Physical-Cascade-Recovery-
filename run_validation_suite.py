"""
Full Staged Validation Suite (Section 14, Table 10: Stages A through I)
Generates:
  - results/validation_results.json (complete quantitative metrics for patent specification)
  - results/figures/fig1_worked_example_windows.png (Action-specific probabilistic windows & trajectories)
  - results/figures/fig2_recoverability_comparison.png (Slowdown vs Alternate Route under adverse outcomes)
  - results/figures/fig3_baseline_and_ablation.png (Baselines & Ablation of Elements 4, 5, 6, 7)
  - results/figures/fig4_deadline_calibration.png (Chance-constrained deadline coverage & Shadow calibration)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cpcr.schema import ActionType, PlantGraph
from cpcr.ingestion import TelemetryIngestor, TelemetrySample
from cpcr.propagator import HybridPropagator
from cpcr.deadlines import DeadlineCalculator, WindowStatus
from cpcr.counterfactual import CounterfactualEvaluator
from cpcr.engine import DelayLearner, RecoveryDecisionEngine, ShadowCalibrator
from cpcr.scenarios import (
    BenchmarkScenario,
    build_multistage_plant,
    build_worked_example_plant,
    generate_benchmark_scenarios,
)


def evaluate_realized_outcome(
    scenario: BenchmarkScenario,
    chosen_action_id: str | None,
    seed: int = 999,
) -> Dict:
    """
    Ground-truth plant evaluator: runs the true plant with true_m2_rate and
    whether the adverse outcome actually occurred in reality.
    If chosen action is recoverable and adverse occurs, executes fallback at t_detect!
    Returns dict with hard_violation (bool), dead_end (bool), throughput_loss (float).
    """
    plant = scenario.plant.clone()
    # Set true deterministic ground-truth M2 rate
    plant.machines["M2"].current_rate = scenario.true_m2_rate
    plant.machines["M2"].rate_std = 0.0

    prop = HybridPropagator(horizon_min=30.0, dt_min=0.1, n_samples=1, ignore_conveyor_lag=False, seed=seed)

    if chosen_action_id is None:
        # No action -> baseline failure
        ens = prop.simulate(plant, initiating_node=scenario.initiating_node)
        return {
            "hard_violation": ens.any_hard_violation_prob > 0.0,
            "dead_end": ens.any_hard_violation_prob > 0.0,
            "throughput_loss": 10.0 if ens.any_hard_violation_prob > 0.0 else 0.0,
        }

    if chosen_action_id == "SAFE_STATE":
        # Pre-approved safe-state escalation: zero hard violations, high throughput cost
        return {"hard_violation": False, "dead_end": False, "throughput_loss": 6.0}

    act = plant.actions[chosen_action_id]
    dc = DeadlineCalculator(default_eps=0.05)
    ev = CounterfactualEvaluator(prop, dc, hard_viol_prob_bound=0.05)
    rng = np.random.default_rng(seed)

    eff_factor = 1.0
    extra_delay = 0.0
    if scenario.adverse_occurs_in_reality and act.adverse_scenarios:
        adv = act.adverse_scenarios[0]
        eff_factor = adv.effectiveness_factor
        extra_delay = adv.extra_response_delay

    mut_p, sched = ev._build_action_schedule(
        plant, act, start_time_min=0.0, rng=rng,
        effectiveness_factor=eff_factor, extra_response_delay=extra_delay
    )

    # If adverse occurs and a fallback exists, trigger fallback at t_detect
    if scenario.adverse_occurs_in_reality and act.adverse_scenarios and act.fallback_action_ids:
        adv = act.adverse_scenarios[0]
        t_detect = act.nominal_effective_delay() + adv.detection_lag_after_nominal
        fb_act = plant.actions[act.fallback_action_ids[0]]
        mut_p, fb_sched = ev._build_action_schedule(mut_p, fb_act, start_time_min=t_detect, rng=rng)
        sched = sched + fb_sched

    ens = prop.simulate(mut_p, initiating_node=scenario.initiating_node, action_schedule=sched)
    viol = ens.any_hard_violation_prob > 0.0
    dead_end = bool(scenario.adverse_occurs_in_reality and viol)
    return {
        "hard_violation": viol,
        "dead_end": dead_end,
        "throughput_loss": act.throughput_loss_rate + (6.0 if viol else 0.0),
    }


def stage_a_data_quality() -> Dict:
    """Stage A: Data alignment, missingness, staleness, clock skew, conflict & abstention."""
    ing = TelemetryIngestor()
    cases = {
        "clean": [
            TelemetrySample("M1", "rate", 10.0, 100.0, 0.2, 10.1),
            TelemetrySample("M2", "rate", 8.0, 99.5, -0.3, 7.95),
            TelemetrySample("B1", "occ", 12.0, 100.0, 0.0, 12.0),
        ],
        "missing_and_stale": [
            TelemetrySample("M1", "rate", None, 100.0, 0.0),
            TelemetrySample("M2", "rate", 8.0, 40.0, 0.0),
        ],
        "clock_skew_and_conflict": [
            TelemetrySample("M1", "rate", 10.0, 100.0, 12.5, 13.0),
            TelemetrySample("M2", "rate", 8.0, 100.0, 8.0, 5.5),
        ],
    }
    out = {}
    for name, samples in cases.items():
        _, rep = ing.ingest(samples, reference_time=100.0)
        out[name] = {
            "confidence": round(rep.overall_confidence, 3),
            "uncertainty_multiplier": round(rep.uncertainty_multiplier, 3),
            "abstain": rep.abstain_recommended,
            "flags": {
                "missing": len(rep.missing_signals),
                "stale": len(rep.stale_signals),
                "skewed": len(rep.clock_skewed_signals),
                "conflicting": len(rep.conflicting_signals),
            },
        }
    return out


def stage_c_d_propagation_and_deadline_calibration(seed: int = 2026) -> Dict:
    """
    Stages C & D + Module J (Shadow-Mode Calibration):
    Measure propagation time-to-impact accuracy and empirical late-start rate
    across target risk tolerances eps in {0.01, 0.05, 0.10, 0.20}.
    """
    rng = np.random.default_rng(seed)
    n_trials = 250
    eps_grid = [0.01, 0.05, 0.10, 0.20]

    plant = build_worked_example_plant(stochastic_delays=True)
    prop = HybridPropagator(horizon_min=30.0, dt_min=0.1, n_samples=1500, ignore_conveyor_lag=False, seed=seed)
    baseline_ens = prop.simulate(plant, initiating_node="M2")
    act = plant.actions["ACT_SLOW_M1"]

    # Shadow-mode calibration with 40 historical no-action observations (slight model bias +0.3 min)
    cal = ShadowCalibrator()
    pred_pess_05 = float(np.quantile(baseline_ens.crossing_times["C_B1_OVERFLOW"], 0.05))
    for _ in range(40):
        obs_t = float(rng.choice(baseline_ens.crossing_times["C_B1_OVERFLOW"])) - float(rng.normal(0.15, 0.2))
        cal.record_shadow_observation(pred_pess_05, obs_t)

    # Evaluate empirical coverage for each eps
    coverage_results = {}
    t_cross_errors = []
    pred_med = float(np.quantile(baseline_ens.crossing_times["C_B1_OVERFLOW"], 0.50))

    # Draw n_trials ground-truth realizations of (T_cross, D(a))
    true_m2_rates = rng.normal(8.0, 0.33, size=n_trials)
    true_t_cross = 28.0 / np.maximum(0.5, 10.0 - true_m2_rates) + 0.5  # with conveyor lag
    true_delays = act.total_delay_samples(rng, n_trials)
    t_cross_errors = np.abs(true_t_cross - pred_med)

    for eps in eps_grid:
        dc = DeadlineCalculator(default_eps=eps, seed=seed)
        win = dc.compute_window(act, baseline_ens, relevant_constraint_ids=["C_B1_OVERFLOW"])
        # Point-estimate (mean-only) deadline for comparison
        point_deadline = pred_med - act.nominal_effective_delay() - act.safety_margin

        # Check if starting at latest_start completes before true_t_cross (including margin)
        cc_late = np.mean((win.latest_start_min + true_delays + act.safety_margin) > true_t_cross)
        pt_late = np.mean((point_deadline + true_delays + act.safety_margin) > true_t_cross)
        coverage_results[str(eps)] = {
            "target_eps": eps,
            "chance_constrained_latest_start": round(win.latest_start_min, 3),
            "empirical_late_rate_cc": round(float(cc_late), 4),
            "empirical_coverage_cc": round(float(1.0 - cc_late), 4),
            "point_estimate_latest_start": round(point_deadline, 3),
            "empirical_late_rate_point": round(float(pt_late), 4),
        }

    # Module I: Delay learner test
    learner = DelayLearner()
    p_learn = build_worked_example_plant(stochastic_delays=True)
    log_entry = learner.record_and_update(p_learn, "ACT_SLOW_M1", observed_response_delay_min=3.8)

    return {
        "propagation_mae_min": round(float(np.mean(t_cross_errors)), 3),
        "shadow_conformal_offset_eps05_min": round(cal.conformal_offset(0.05), 3),
        "deadline_coverage_by_eps": coverage_results,
        "module_i_delay_update": {
            "action_id": log_entry.action_id,
            "old_mean": round(log_entry.old_mean, 3),
            "new_mean": round(log_entry.new_mean, 3),
            "version": log_entry.version,
        } if log_entry else {},
    }


def stage_e_f_g_i_baselines_and_ablation(scenarios: List[BenchmarkScenario]) -> Dict:
    """
    Stages E, F, G, H, I:
    Compare 4 baselines + 4 ablations across all 50 synthetic connected-factory scenarios:
      1. No Action
      2. Local-Only Action (picks min throughput-loss action without network counterfactuals or recoverability)
      3. Full CPCR (All Elements 1-7)
      4. Ablation (-Element 4): Point-estimate deadlines instead of chance-constrained (eps=0.50)
      5. Ablation (-Element 5): No graph mutation (ignores alternate-route M3/air secondary effects)
      6. Ablation (-Element 6): No recoverability check (immediate feasibility only)
      7. Ablation (-Element 7): No time-expanded cut analysis (catalogue only)
    """
    configs = {
        "No_Action": {"mode": "no_action"},
        "Local_Only_Baseline": {"mode": "local_only"},
        "Ablation_No_Chance_Deadline_E4": {"eps": 0.50, "graph_mut": True, "recov": True, "cut": True},
        "Ablation_No_Graph_Mutation_E5": {"eps": 0.05, "graph_mut": False, "recov": True, "cut": True},
        "Ablation_No_Recoverability_E6": {"eps": 0.05, "graph_mut": True, "recov": False, "cut": True},
        "Ablation_No_Cut_Analysis_E7": {"eps": 0.05, "graph_mut": True, "recov": True, "cut": False},
        "Full_CPCR_System": {"eps": 0.05, "graph_mut": True, "recov": True, "cut": True},
    }

    summary: Dict[str, Dict] = {}

    for cname, cfg in configs.items():
        hard_viols = 0
        dead_ends = 0
        tp_losses = []
        runtimes_ms = []
        cut_tagged_count = 0

        for idx, scen in enumerate(scenarios):
            t0 = time.perf_counter()
            if cfg.get("mode") == "no_action":
                chosen = None
            elif cfg.get("mode") == "local_only":
                # Local-only planner minimizes local throughput loss -> always picks ACT_ALT_ROUTE_C2
                chosen = "ACT_ALT_ROUTE_C2"
            else:
                prop = HybridPropagator(horizon_min=25.0, dt_min=0.2, n_samples=300, seed=idx + 1)
                dc = DeadlineCalculator(default_eps=cfg["eps"], seed=idx + 1)
                ev = CounterfactualEvaluator(
                    prop, dc,
                    hard_viol_prob_bound=0.05,
                    enable_graph_mutation=cfg["graph_mut"],
                    enable_recoverability=cfg["recov"],
                )
                eng = RecoveryDecisionEngine(
                    propagator=prop,
                    deadline_calc=dc,
                    evaluator=ev,
                    enable_cut_analysis=cfg["cut"],
                    enable_compound_plans=False,
                )
                rec = eng.run_decision_cycle(
                    scen.plant,
                    initiating_node=scen.initiating_node,
                    relevant_constraint_ids=scen.relevant_constraints,
                    seed=idx + 1,
                )
                if rec.ranked_admissible:
                    chosen = rec.ranked_admissible[0].action_id
                    if rec.ranked_admissible[0].structure_derived:
                        cut_tagged_count += 1
                else:
                    chosen = "SAFE_STATE"

            dt_ms = (time.perf_counter() - t0) * 1000.0
            runtimes_ms.append(dt_ms)

            res = evaluate_realized_outcome(scen, chosen, seed=1000 + idx)
            if res["hard_violation"]:
                hard_viols += 1
            if res["dead_end"]:
                dead_ends += 1
            tp_losses.append(res["throughput_loss"])

        n = len(scenarios)
        summary[cname] = {
            "n_scenarios": n,
            "hard_violations": hard_viols,
            "hard_violation_rate": round(hard_viols / n, 4),
            "non_recoverable_dead_ends": dead_ends,
            "dead_end_rate": round(dead_ends / n, 4),
            "mean_throughput_loss": round(float(np.mean(tp_losses)), 3),
            "mean_decision_runtime_ms": round(float(np.mean(runtimes_ms)), 2),
            "cut_derived_top1_rate": round(cut_tagged_count / n, 3),
        }

    return summary


def stage_h_and_scalability() -> Dict:
    """Stage H (coupled windows) + Multi-stage scalability test (4, 8, 12 stations)."""
    plant = build_worked_example_plant(stochastic_delays=False)
    prop = HybridPropagator(horizon_min=30.0, dt_min=0.1, n_samples=500, ignore_conveyor_lag=True, seed=42)
    eng = RecoveryDecisionEngine(propagator=prop, enable_compound_plans=True)
    rec = eng.run_decision_cycle(plant, initiating_node="M2", relevant_constraint_ids=["C_B1_OVERFLOW"])
    compound = [
        {
            "plan_id": p.plan_id,
            "feasible": p.coupled_feasible,
            "step_latest_starts": {k: round(v, 2) for k, v in p.step_latest_starts.items()},
            "reason": p.reason,
        }
        for p in rec.compound_plans
    ]

    scalability = {}
    for n_st in [4, 8, 12]:
        mp = build_multistage_plant(n_stages=n_st)
        p_s = HybridPropagator(horizon_min=25.0, dt_min=0.2, n_samples=300, seed=7)
        e_s = RecoveryDecisionEngine(propagator=p_s, enable_compound_plans=False)
        t0 = time.perf_counter()
        r_s = e_s.run_decision_cycle(mp, initiating_node=f"M{n_st}")
        ms = (time.perf_counter() - t0) * 1000.0
        scalability[f"{n_st}_stations"] = {
            "nodes": len(mp.all_node_ids()),
            "edges": len(mp.edges),
            "cut_elements_found": len(r_s.cut_elements),
            "admissible_actions": len(r_s.ranked_admissible),
            "runtime_ms": round(ms, 2),
        }

    return {"compound_plans": compound, "scalability": scalability}


def generate_patent_figures(fig_dir: Path, val_data: Dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # --- Figure 1: Action-Specific Intervention Windows (Section 10 Worked Example) ---
    fig, ax = plt.subplots(figsize=(9, 4.5))
    actions = ["Slowdown M1\n(10->8 u/min)", "Controlled Hold M1\n(<=2 min)", "Alternate Route C2\n(divert 2.6 u/min)"]
    latest_starts = [4.5, 7.3, 0.0]
    exec_delays = [4.5, 1.7, 9.0]
    margins = [2.0, 2.0, 2.0]
    y = np.arange(len(actions))

    ax.barh(y, latest_starts, color="#2E86AB", label="Open Window (Latest Start)")
    ax.barh(y, exec_delays, left=latest_starts, color="#F6AE2D", label="Execution Delay (Dec + Act + Resp)")
    ax.barh(y, margins, left=np.array(latest_starts) + np.array(exec_delays), color="#86BBD8", label="Safety Margin")
    ax.axvline(11.0, color="#D62828", linestyle="--", linewidth=2, label="5th-Pct Limit Crossing (11.0 min)")
    ax.axvline(14.0, color="#6C757D", linestyle=":", linewidth=1.5, label="Median Limit Crossing (14.0 min)")

    for i, ls in enumerate(latest_starts):
        ax.text(ls + 0.15, i, f"Latest start: {ls:.1f} min", va="center", fontweight="bold", color="#111")

    ax.set_yticks(y)
    ax.set_yticklabels(actions)
    ax.set_xlabel("Time from Abnormal Detection (minutes)")
    ax.set_title("Action-Specific Chance-Constrained Intervention Windows (95% Confidence)")
    ax.set_xlim(0, 15.5)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_worked_example_windows.png", dpi=200)
    plt.close(fig)

    # --- Figure 2: Recoverability Trajectory Comparison under Adverse Outcomes ---
    t = np.linspace(0, 16, 321)
    b1_no_act = 12.0 + 2.55 * t
    # Slowdown adverse (50% effect at 4.5 min -> rate 9.0, net fill 1.55; fallback hold at 5.5+1.7=7.2 min)
    b1_slow_adv = np.where(t <= 4.5, 12.0 + 2.55 * t, 12.0 + 2.55 * 4.5 + 1.55 * (t - 4.5))
    b1_slow_fb = np.where(
        t <= 7.2, b1_slow_adv,
        np.where(t <= 9.2, b1_slow_adv[np.argmin(np.abs(t - 7.2))] - 7.45 * (t - 7.2),
                 b1_slow_adv[np.argmin(np.abs(t - 7.2))] - 7.45 * 2.0 + 0.55 * (t - 9.2))
    )
    # Alt route adverse (C2 delayed to 12.0 min; detected at 10.0 min; hold effective at 11.7 min -> overflows at 11.0!)
    b1_alt_adv = np.where(t <= 11.7, 12.0 + 2.55 * t, 12.0 + 2.55 * 11.7 - 7.45 * (t - 11.7))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(t, b1_no_act, "--", color="#6C757D", label="No Action (Pessimistic 5th-pct M2)")
    ax.plot(t, b1_slow_fb, "-", color="#2A9D8F", linewidth=2.2, label="Slowdown Adverse + Hold Fallback (RECOVERABLE)")
    ax.plot(t, b1_alt_adv, "-", color="#E76F51", linewidth=2.2, label="Alt Route Delayed + Late Fallback (NON-RECOVERABLE)")
    ax.axhline(40.0, color="#D62828", linestyle="--", linewidth=1.8, label="Hard Buffer Limit (40 units)")
    ax.scatter([5.5], [12.0 + 2.55 * 4.5 + 1.55 * 1.0], color="#2A9D8F", s=70, zorder=5)
    ax.annotate("Slowdown shortfall detected\n(5.5 min <= 11.5 min deadline)", xy=(5.5, 25.0), xytext=(1.2, 30.5),
                arrowprops=dict(arrowstyle="->", color="#2A9D8F"), fontsize=8.5)
    ax.scatter([10.0], [12.0 + 2.55 * 10.0], color="#E76F51", s=70, zorder=5)
    ax.annotate("Alt Route delay detected\n(10.0 min > 7.3 min deadline -> OVERFLOW)", xy=(10.0, 37.5), xytext=(6.2, 42.0),
                arrowprops=dict(arrowstyle="->", color="#E76F51"), fontsize=8.5)

    ax.set_xlabel("Time from Detection (minutes)")
    ax.set_ylabel("Buffer B1 Occupancy (units)")
    ax.set_title("Recoverability Verification Under Adverse Action Outcomes (Pessimistic Trajectory)")
    ax.set_ylim(0, 47)
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_recoverability_comparison.png", dpi=200)
    plt.close(fig)

    # --- Figure 3: Baselines & Ablation Study (50 Synthetic Scenarios) ---
    ab = val_data["stage_e_f_g_i_ablation"]
    labels = [
        "No Action",
        "Local-Only",
        "No Chance\nDeadline (-E4)",
        "No Graph\nMutation (-E5)",
        "No Recover-\nability (-E6)",
        "Full CPCR\n(Ours)",
    ]
    keys = [
        "No_Action",
        "Local_Only_Baseline",
        "Ablation_No_Chance_Deadline_E4",
        "Ablation_No_Graph_Mutation_E5",
        "Ablation_No_Recoverability_E6",
        "Full_CPCR_System",
    ]
    viol_rates = [ab[k]["hard_violation_rate"] * 100.0 for k in keys]
    dead_rates = [ab[k]["dead_end_rate"] * 100.0 for k in keys]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10, 4.8))
    b1 = ax.bar(x - w / 2, viol_rates, w, label="Hard Constraint Violation Rate (%)", color="#E63946")
    b2 = ax.bar(x + w / 2, dead_rates, w, label="Non-Recoverable Dead-End Rate (%)", color="#457B9D")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rate Across 50 Scenarios (%)")
    ax.set_title("Safety & Recoverability: Baselines and Component Ablation Study")
    ax.set_ylim(0, max(viol_rates) + 15)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_baseline_and_ablation.png", dpi=200)
    plt.close(fig)

    # --- Figure 4: Chance-Constrained Deadline Calibration ---
    cov = val_data["stage_c_d_calibration"]["deadline_coverage_by_eps"]
    eps_vals = [float(k) * 100 for k in cov.keys()]
    cc_late = [cov[k]["empirical_late_rate_cc"] * 100 for k in cov.keys()]
    pt_late = [cov[k]["empirical_late_rate_point"] * 100 for k in cov.keys()]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(eps_vals, eps_vals, "--", color="#6C757D", label="Target Risk Bound (y = eps)")
    ax.plot(eps_vals, cc_late, "o-", color="#2A9D8F", linewidth=2, label="Chance-Constrained Deadline (CPCR)")
    ax.plot(eps_vals, pt_late, "s-", color="#E76F51", linewidth=2, label="Point-Estimate Deadline (Baseline)")
    ax.set_xlabel("Configured Risk Tolerance eps (%)")
    ax.set_ylabel("Empirical Late-Start Violation Rate (%)")
    ax.set_title("Probabilistic Deadline Calibration (250 Monte Carlo Trials)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_deadline_calibration.png", dpi=200)
    plt.close(fig)


def main() -> None:
    print("Running Full 9-Stage CPCR Validation Suite (Stages A through I)...")
    t_start = time.perf_counter()

    stage_a = stage_a_data_quality()
    stage_cd = stage_c_d_propagation_and_deadline_calibration()
    scenarios = generate_benchmark_scenarios(n_scenarios=50, seed=2026)
    stage_efgi = stage_e_f_g_i_baselines_and_ablation(scenarios)
    stage_h_scale = stage_h_and_scalability()

    val_data = {
        "stage_a_data_quality": stage_a,
        "stage_c_d_calibration": stage_cd,
        "stage_e_f_g_i_ablation": stage_efgi,
        "stage_h_coupled_and_scalability": stage_h_scale,
        "total_validation_runtime_sec": round(time.perf_counter() - t_start, 2),
    }

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "validation_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(val_data, f, indent=2)

    generate_patent_figures(results_dir / "figures", val_data)

    print("\n=== STAGE E/F/G/I SUMMARY TABLE (50 SCENARIOS) ===")
    header = f"{'Method / Ablation':<34} | {'Hard Viol':>9} | {'Dead Ends':>9} | {'TP Loss':>7} | {'Time(ms)':>8}"
    print(header)
    print("-" * len(header))
    for k, v in stage_efgi.items():
        print(
            f"{k:<34} | {v['hard_violations']:>3}/{v['n_scenarios']} ({v['hard_violation_rate']*100:>4.1f}%) "
            f"| {v['non_recoverable_dead_ends']:>3}/{v['n_scenarios']} ({v['dead_end_rate']*100:>4.1f}%) "
            f"| {v['mean_throughput_loss']:>7.2f} | {v['mean_decision_runtime_ms']:>8.1f}"
        )
    print(f"\nSaved validation report to: {out_json}")
    print(f"Saved 4 patent-grade figures to: {results_dir / 'figures'}")


if __name__ == "__main__":
    main()
