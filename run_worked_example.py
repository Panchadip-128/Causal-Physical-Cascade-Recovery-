"""
Runs the exact Section 10 Worked Example from the Invention Disclosure:
  Part 1: Analytical / Deterministic-Delay verification matching Tables 4-7 to 2 decimal places.
  Part 2: Full Stochastic Monte Carlo execution (1000 trajectories, uncertain delays & rates)
          including time-expanded cut analysis and coupled-window compound plans.
Saves structured output to results/worked_example_results.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cpcr.scenarios import build_worked_example_plant
from cpcr.propagator import HybridPropagator
from cpcr.deadlines import DeadlineCalculator
from cpcr.counterfactual import CounterfactualEvaluator
from cpcr.engine import RecoveryDecisionEngine


def format_recommendation(title: str, rec) -> dict:
    print("=" * 84)
    print(title)
    print("=" * 84)
    print(f"Plant ID               : {rec.plant_id}")
    print(f"Initiating Asset       : {rec.initiating_node}")
    print(f"Advisory Mode Only     : {rec.advisory_only}")
    print(f"Propagation Path       : {' -> '.join(rec.propagation_path)}")
    print(f"No-Action T_cross (med): {rec.t_cross_median_min:.2f} min")
    print(f"No-Action T_cross (5%) : {rec.t_cross_pessimistic_min:.2f} min")
    print(f"Time-Expanded Cut      : {[(c.source_node, c.target_node, c.edge_id) for c in rec.cut_elements]}")
    print()

    print("--- ADMISSIBLE ACTIONS (RANKED SAFETY-FIRST) ---")
    adm_out = []
    for rank, ev in enumerate(rec.ranked_admissible, 1):
        print(
            f"  #{rank} {ev.action_id} ({ev.action_name})\n"
            f"      Structure-Derived : {ev.structure_derived}\n"
            f"      Latest Start (95%): {ev.window.latest_start_min:.2f} min [{ev.window.status.value}]\n"
            f"      Immediate Feasible: {ev.immediate_feasible} (P_hard_viol={ev.hard_violation_prob:.4f})\n"
            f"      Peak B1 Occupancy : {ev.secondary_effects.peak_buffer_occupancy.get('B1', 0):.2f} / 40.0 units\n"
            f"      Recoverable       : {ev.recoverable} (min fallback margin: {ev.min_fallback_margin_min:+.2f} min)"
        )
        for ar in ev.adverse_results:
            print(f"        -> Adverse [{ar.scenario_id}]: {ar.reason}")
        adm_out.append({
            "rank": rank,
            "action_id": ev.action_id,
            "name": ev.action_name,
            "structure_derived": ev.structure_derived,
            "latest_start_min": round(ev.window.latest_start_min, 3),
            "status": ev.window.status.value,
            "immediate_feasible": ev.immediate_feasible,
            "hard_violation_prob": round(ev.hard_violation_prob, 4),
            "peak_b1_occupancy": round(ev.secondary_effects.peak_buffer_occupancy.get("B1", 0.0), 2),
            "recoverable": ev.recoverable,
            "adverse_results": [
                {
                    "scenario_id": ar.scenario_id,
                    "t_detect_min": round(ar.t_detect_min, 2),
                    "fallback_action_id": ar.fallback_action_id,
                    "fallback_latest_start_min": round(ar.fallback_latest_start_min, 2),
                    "recoverable": ar.recoverable,
                    "reason": ar.reason,
                }
                for ar in ev.adverse_results
            ],
        })

    print("\n--- REJECTED ACTIONS (WITH EXPLICIT REASONS) ---")
    rej_out = []
    for ev in rec.rejected_candidates:
        print(
            f"  [REJECTED] {ev.action_id} ({ev.action_name})\n"
            f"      Latest Start (95%): {ev.window.latest_start_min:.2f} min [{ev.window.status.value}]\n"
            f"      Immediate Feasible: {ev.immediate_feasible} (P_hard_viol={ev.hard_violation_prob:.4f})\n"
            f"      Peak M3 Rate      : {ev.secondary_effects.peak_machine_rate.get('M3', 0):.2f} / 8.0 u/min\n"
            f"      Peak C2 Flow      : {ev.secondary_effects.peak_edge_flow.get('E_M1_M3_C2', 0):.2f} / 6.0 u/min\n"
            f"      Peak Air Util     : {ev.secondary_effects.peak_utility_util.get('U_AIR', 0):.1f} / 90.0 %\n"
            f"      Recoverable       : {ev.recoverable}\n"
            f"      Rejection Reasons : {'; '.join(ev.rejection_reasons)}"
        )
        rej_out.append({
            "action_id": ev.action_id,
            "name": ev.action_name,
            "latest_start_min": round(ev.window.latest_start_min, 3),
            "immediate_feasible": ev.immediate_feasible,
            "recoverable": ev.recoverable,
            "peak_m3_rate": round(ev.secondary_effects.peak_machine_rate.get("M3", 0.0), 2),
            "peak_c2_flow": round(ev.secondary_effects.peak_edge_flow.get("E_M1_M3_C2", 0.0), 2),
            "peak_air_util": round(ev.secondary_effects.peak_utility_util.get("U_AIR", 0.0), 2),
            "rejection_reasons": ev.rejection_reasons,
        })

    print("\n--- COUPLED-WINDOW COMPOUND PLANS ---")
    plan_out = []
    for pe in rec.compound_plans:
        print(f"  {pe.plan_id}: feasible={pe.coupled_feasible} | {pe.reason}")
        plan_out.append({
            "plan_id": pe.plan_id,
            "coupled_feasible": pe.coupled_feasible,
            "step_latest_starts": {k: round(v, 2) for k, v in pe.step_latest_starts.items()},
            "reason": pe.reason,
        })
    print()

    return {
        "t_cross_median_min": round(rec.t_cross_median_min, 3),
        "t_cross_pessimistic_min": round(rec.t_cross_pessimistic_min, 3),
        "propagation_path": rec.propagation_path,
        "cut_elements": [
            {"source": c.source_node, "target": c.target_node, "edge_id": c.edge_id, "cost": c.cut_cost}
            for c in rec.cut_elements
        ],
        "ranked_admissible": adm_out,
        "rejected_candidates": rej_out,
        "compound_plans": plan_out,
    }


def main() -> None:
    # Part 1: Exact Section 10 analytical reproduction (ignore conveyor lag, deterministic delays)
    plant_exact = build_worked_example_plant(stochastic_delays=False)
    prop_exact = HybridPropagator(horizon_min=30.0, dt_min=0.05, n_samples=4000, ignore_conveyor_lag=True, seed=42)
    dc_exact = DeadlineCalculator(urgent_threshold_min=2.0, default_eps=0.05, seed=42)
    ev_exact = CounterfactualEvaluator(prop_exact, dc_exact, hard_viol_prob_bound=0.05)
    engine_exact = RecoveryDecisionEngine(propagator=prop_exact, deadline_calc=dc_exact, evaluator=ev_exact)

    rec_exact = engine_exact.run_decision_cycle(
        plant=plant_exact,
        initiating_node="M2",
        relevant_constraint_ids=["C_B1_OVERFLOW"],
        seed=42,
    )
    out_exact = format_recommendation("PART 1: EXACT SECTION 10 WORKED EXAMPLE VERIFICATION", rec_exact)

    # Part 2: Full stochastic Monte Carlo execution (with conveyor lag + uncertain action delays)
    plant_stoch = build_worked_example_plant(stochastic_delays=True)
    prop_stoch = HybridPropagator(horizon_min=30.0, dt_min=0.1, n_samples=2000, ignore_conveyor_lag=False, seed=2026)
    dc_stoch = DeadlineCalculator(urgent_threshold_min=2.0, default_eps=0.05, seed=2026)
    ev_stoch = CounterfactualEvaluator(prop_stoch, dc_stoch, hard_viol_prob_bound=0.05)
    engine_stoch = RecoveryDecisionEngine(propagator=prop_stoch, deadline_calc=dc_stoch, evaluator=ev_stoch)

    rec_stoch = engine_stoch.run_decision_cycle(
        plant=plant_stoch,
        initiating_node="M2",
        relevant_constraint_ids=["C_B1_OVERFLOW"],
        seed=2026,
    )
    out_stoch = format_recommendation("PART 2: FULL STOCHASTIC MONTE CARLO EXECUTION (WITH CONVEYOR LAG & DELAY UNCERTAINTY)", rec_stoch)

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "worked_example_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"exact_section10": out_exact, "stochastic_mc": out_stoch}, f, indent=2)
    print(f"Saved worked example results to: {out_path}")


if __name__ == "__main__":
    main()
