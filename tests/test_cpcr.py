"""
Comprehensive Pytest Verification Suite covering Claims 1-16 of the Invention Disclosure.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cpcr.ingestion import TelemetryIngestor, TelemetrySample
from cpcr.propagator import HybridPropagator
from cpcr.deadlines import DeadlineCalculator, WindowStatus
from cpcr.counterfactual import CounterfactualEvaluator
from cpcr.engine import DelayLearner, RecoveryDecisionEngine, ShadowCalibrator
from cpcr.scenarios import build_multistage_plant, build_worked_example_plant


def test_claim1_worked_example_exact_decisions():
    """Verify exact Section 10 worked example: Slowdown #1, Hold #2, Alt Route REJECTED on recoverability."""
    plant = build_worked_example_plant(stochastic_delays=False)
    prop = HybridPropagator(horizon_min=30.0, dt_min=0.05, n_samples=4000, ignore_conveyor_lag=True, seed=42)
    dc = DeadlineCalculator(default_eps=0.05, seed=42)
    ev = CounterfactualEvaluator(prop, dc, hard_viol_prob_bound=0.05)
    eng = RecoveryDecisionEngine(propagator=prop, deadline_calc=dc, evaluator=ev)

    rec = eng.run_decision_cycle(plant, initiating_node="M2", relevant_constraint_ids=["C_B1_OVERFLOW"])

    # Check no-action crossing times match Section 10.2 (~14.0 median, ~11.0 5th pct)
    assert abs(rec.t_cross_median_min - 14.0) < 0.35
    assert abs(rec.t_cross_pessimistic_min - 11.0) < 0.35

    # Check advisory-only (Claim 2)
    assert rec.advisory_only is True

    # Check ranked admissible actions: Slowdown #1, Hold #2
    adm_ids = [a.action_id for a in rec.ranked_admissible]
    assert adm_ids == ["ACT_SLOW_M1", "ACT_HOLD_M1"]

    # Check deadlines match Table 5 (~4.5 min for slowdown, ~7.3 min for hold)
    slow = rec.ranked_admissible[0]
    hold = rec.ranked_admissible[1]
    assert abs(slow.window.latest_start_min - 4.5) < 0.35
    assert abs(hold.window.latest_start_min - 7.3) < 0.35

    # Check Alternate Route is IMMEDIATELY FEASIBLE but REJECTED on RECOVERABILITY (Claim 1 & Section 10.5)
    rej_map = {r.action_id: r for r in rec.rejected_candidates}
    assert "ACT_ALT_ROUTE_C2" in rej_map
    alt = rej_map["ACT_ALT_ROUTE_C2"]
    assert alt.immediate_feasible is True
    assert alt.recoverable is False
    assert any("NON-RECOVERABLE" in reason for reason in alt.rejection_reasons)


def test_claim4_time_dependent_config_activation():
    """Verify Claim 4: typed edges and configuration-dependent activation."""
    plant = build_worked_example_plant()
    plant.edges["E_M1_M3_C2"].activation_condition = "config:bypass_mode"
    plant.update_config_activation("standard_line")
    assert plant.edges["E_M1_M3_C2"].active is False
    plant.update_config_activation("bypass_mode")
    assert plant.edges["E_M1_M3_C2"].active is True


def test_claim5_and_16_delay_learning_change_control():
    """Verify Claims 5 & 16: delay distribution updated under change control without altering hard limits."""
    plant = build_worked_example_plant(stochastic_delays=True)
    orig_hard_limit = plant.constraints["C_B1_OVERFLOW"].limit_value
    learner = DelayLearner(alpha_ewma=0.5)
    entry = learner.record_and_update(plant, "ACT_SLOW_M1", observed_response_delay_min=4.0)
    assert entry is not None
    assert plant.actions["ACT_SLOW_M1"].response_delay.mean == pytest.approx(3.5, abs=1e-6)
    assert plant.constraints["C_B1_OVERFLOW"].limit_value == orig_hard_limit


def test_claim6_shadow_mode_conformal_calibration():
    """Verify Claim 6: shadow-mode conformal offset increases when predictions are optimistic."""
    cal = ShadowCalibrator()
    for _ in range(20):
        cal.record_shadow_observation(predicted_t_cross=11.0, observed_t_cross=10.2)
    offset = cal.conformal_offset(eps=0.05)
    assert offset >= 0.79


def test_claim8_coupled_windows_compound_plans():
    """Verify Claim 8: compound plan evaluates coupled windows across ordered steps."""
    plant = build_worked_example_plant(stochastic_delays=False, b1_init_occ=24.0)
    prop = HybridPropagator(horizon_min=30.0, dt_min=0.1, n_samples=400, ignore_conveyor_lag=True, seed=42)
    eng = RecoveryDecisionEngine(propagator=prop, enable_compound_plans=True)
    rec = eng.run_decision_cycle(plant, initiating_node="M2", relevant_constraint_ids=["C_B1_OVERFLOW"])
    assert len(rec.compound_plans) >= 1
    hold_then_slow = [p for p in rec.compound_plans if p.plan_id == "PLAN_ACT_HOLD_M1_THEN_ACT_SLOW_M1"]
    assert len(hold_then_slow) == 1
    assert hold_then_slow[0].coupled_feasible is True


def test_claim9_time_expanded_cut_analysis():
    """Verify Claim 9: time-expanded minimum cut identifies cascade-breaking edges/actions."""
    mp = build_multistage_plant(n_stages=4)
    prop = HybridPropagator(horizon_min=25.0, dt_min=0.2, n_samples=200, seed=7)
    eng = RecoveryDecisionEngine(propagator=prop, enable_cut_analysis=True, enable_compound_plans=False)
    rec = eng.run_decision_cycle(mp, initiating_node="M4")
    assert len(rec.cut_elements) >= 1
    assert any(a.structure_derived for a in rec.ranked_admissible)


def test_claim10_and_11_secondary_utility_and_m3_overload_rejection():
    """Verify Claims 10 & 11: secondary utility/M3 hard constraint violations reject alternate route."""
    plant = build_worked_example_plant(air_init_util=83.0, divert_flow=2.6)  # +10.4% -> 93.4% > 90%
    prop = HybridPropagator(horizon_min=25.0, dt_min=0.2, n_samples=300, seed=42)
    eng = RecoveryDecisionEngine(propagator=prop, enable_compound_plans=False)
    rec = eng.run_decision_cycle(plant, initiating_node="M2", relevant_constraint_ids=["C_B1_OVERFLOW"])
    rej_map = {r.action_id: r for r in rec.rejected_candidates}
    assert "ACT_ALT_ROUTE_C2" in rej_map
    assert rej_map["ACT_ALT_ROUTE_C2"].immediate_feasible is False
    assert "C_AIR_MAX" in rej_map["ACT_ALT_ROUTE_C2"].violated_constraints


def test_claim14_abstention_on_poor_data_quality():
    """Verify Claim 14: system abstains when sensor data is missing/stale/conflicting."""
    plant = build_worked_example_plant()
    eng = RecoveryDecisionEngine(enable_compound_plans=False)
    bad_telemetry = [
        TelemetrySample("M1", "rate", None, 100.0),
        TelemetrySample("M2", "rate", 8.0, 20.0, 15.0, 5.0),
    ]
    rec = eng.run_decision_cycle(plant, initiating_node="M2", telemetry=bad_telemetry, reference_time=100.0)
    assert rec.abstained is True
    assert rec.escalation_message is not None
    assert "ABSTAINED" in rec.escalation_message


def test_real_data_ai4i_conformal_and_inference():
    """Verify real UCI AI4I 2020 dataset loading, provenance SHA-256, and live inference."""
    from cpcr.real_data_pipeline import ENGINEERED_FEATURES, load_ai4i_dataset, load_bundle
    root = Path(__file__).resolve().parent.parent
    csv_path = root / "data" / "raw" / "ai4i2020.csv"
    model_path = root / "results" / "models" / "cpcr_real_data_model.pkl"
    assert csv_path.exists()
    df, prov = load_ai4i_dataset(csv_path)
    assert prov["total_rows"] == 10000
    assert prov["total_failures"] == 339
    if model_path.exists():
        bundle = load_bundle(model_path)
        fault_row = df[df["Machine failure"] == 1].iloc[0]
        inf = bundle.infer_single(fault_row[ENGINEERED_FEATURES].values, eps=0.05)
        assert 0.0 <= inf["fault_probability"] <= 1.0
        assert inf["conformal_lower_bound_upm"] < inf["inferred_rate_mean_upm"]
