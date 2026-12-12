"""
Reproducible Synthetic Connected-Factory Environment & Scenarios (Section 10 & Section 12).
Includes:
  1. build_worked_example_plant(): Exact reproduction of Section 10 (Tables 4-7)
     M1 -> C1 -> B1 -> M2, with alternate route C2 -> M3 and shared compressed air U_AIR.
  2. generate_benchmark_scenarios(): Reproducible suite of 60 industrial cascade scenarios
     covering cycle-time drift, buffer saturation, shared-utility overload, alternate-route
     overload, delayed stabilisation recoverability traps, and multi-stage topologies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from .schema import (
    ActionRecord,
    ActionType,
    AdverseScenarioSpec,
    BufferNode,
    ConstraintRecord,
    ConstraintSeverity,
    ControlNode,
    DelayDist,
    DependencyEdge,
    EdgeType,
    MachineNode,
    PlantGraph,
    Provenance,
    UtilityNode,
)


def build_worked_example_plant(
    stochastic_delays: bool = False,
    m2_rate_mean: float = 8.0,
    m2_rate_std: float = 0.33,
    b1_init_occ: float = 12.0,
    m3_init_load: float = 5.2,
    air_init_util: float = 70.0,
    divert_flow: float = 2.6,
    c2_adverse_extra_delay: float = 3.0,
) -> PlantGraph:
    """
    Build the exact Section 10 Worked Example industrial production line:
      - M1 (Cutting machine): 10.0 u/min nominal, healthy
      - C1 (Primary conveyor): 0.5 min transit delay, 12 u/min capacity
      - B1 (Buffer): 40 units capacity, 12 units initial occupancy (30%)
      - M2 (Downstream machining): tool-wear drift -> 8.0 u/min (std 0.33 -> 5th pct 7.45 u/min)
      - C2 (Alternate conveyor): capacity 6 u/min, initially inactive
      - M3 (Alternate machining): rated 8.0 u/min (hard limit), current load 5.2 u/min
      - U_AIR (Shared compressed air): 70% util, hard limit 90%, shared by M2 and M3
    """
    d_scale = 0.10 if stochastic_delays else 0.0

    plant = PlantGraph(plant_id="WORKED_EXAMPLE_LINE_A", production_config="standard_line")

    plant.machines["M1"] = MachineNode(
        node_id="M1",
        name="Cutting Machine M1",
        operating_state="running",
        nominal_capacity=10.0,
        current_rate=10.0,
        rate_std=0.0,
        hard_rate_limit=12.0,
        health_index=0.98,
        utility_draw_per_unit=0.0,
        approved_actions=["ACT_SLOW_M1", "ACT_HOLD_M1", "ACT_ALT_ROUTE_C2"],
    )
    plant.machines["M2"] = MachineNode(
        node_id="M2",
        name="Downstream Machining Station M2",
        operating_state="degraded",
        nominal_capacity=10.0,
        current_rate=m2_rate_mean,
        rate_std=m2_rate_std,
        hard_rate_limit=10.0,
        health_index=0.72,
        utility_draw_per_unit=3.0,
        approved_actions=[],
    )
    plant.machines["M3"] = MachineNode(
        node_id="M3",
        name="Alternate Machining Station M3",
        operating_state="running",
        nominal_capacity=8.0,
        current_rate=m3_init_load,
        rate_std=0.0,
        hard_rate_limit=8.0,
        health_index=0.95,
        utility_draw_per_unit=4.0,
        approved_actions=[],
    )

    plant.buffers["B1"] = BufferNode(
        node_id="B1",
        name="Intermediate Buffer B1",
        occupancy=b1_init_occ,
        max_capacity=40.0,
        min_safe_level=0.0,
        inflow_rate=10.0,
        outflow_rate=m2_rate_mean,
    )

    plant.utilities["U_AIR"] = UtilityNode(
        node_id="U_AIR",
        name="Shared Compressed-Air Supply",
        supply_capacity=100.0,
        current_utilisation=air_init_util,
        hard_limit=90.0,
        soft_limit=85.0,
        consuming_nodes=["M2", "M3"],
    )

    plant.controls["PLC_LINE_A"] = ControlNode(
        node_id="PLC_LINE_A",
        name="Line A Supervisory PLC",
        interlocks=["B1_OVERFLOW_TRIP", "M3_OVERLOAD_TRIP", "AIR_LOW_PRESSURE_TRIP"],
        authority_level="advisory",
    )

    # Typed dependency edges (Table 3)
    plant.edges["E_M1_B1"] = DependencyEdge(
        edge_id="E_M1_B1",
        source="M1",
        target="B1",
        edge_type=EdgeType.MATERIAL,
        capacity=12.0,
        delay=DelayDist(0.5, 0.05 if stochastic_delays else 0.0),
        active=True,
        activation_condition="default_production_mode",
        provenance=Provenance.ENGINEERING_CONFIGURED,
        confidence=0.99,
    )
    plant.edges["E_B1_M2"] = DependencyEdge(
        edge_id="E_B1_M2",
        source="B1",
        target="M2",
        edge_type=EdgeType.MATERIAL,
        capacity=12.0,
        delay=DelayDist(0.1, 0.0),
        active=True,
        activation_condition="default_production_mode",
        provenance=Provenance.ENGINEERING_CONFIGURED,
        confidence=0.99,
    )
    plant.edges["E_M1_M3_C2"] = DependencyEdge(
        edge_id="E_M1_M3_C2",
        source="M1",
        target="M3",
        edge_type=EdgeType.MATERIAL,
        capacity=6.0,
        delay=DelayDist(1.0, 0.1 if stochastic_delays else 0.0),
        active=False,  # Inactive until graph-mutating alternate route action activates it
        activation_condition="action:ACT_ALT_ROUTE_C2",
        provenance=Provenance.ENGINEERING_CONFIGURED,
        confidence=0.95,
    )
    plant.edges["E_AIR_M2"] = DependencyEdge(
        edge_id="E_AIR_M2",
        source="U_AIR",
        target="M2",
        edge_type=EdgeType.UTILITY,
        capacity=50.0,
        delay=DelayDist(0.1, 0.0),
        active=True,
        activation_condition="default_production_mode",
        provenance=Provenance.ENGINEERING_CONFIGURED,
        confidence=0.98,
    )
    plant.edges["E_AIR_M3"] = DependencyEdge(
        edge_id="E_AIR_M3",
        source="U_AIR",
        target="M3",
        edge_type=EdgeType.UTILITY,
        capacity=50.0,
        delay=DelayDist(0.1, 0.0),
        active=True,
        activation_condition="default_production_mode",
        provenance=Provenance.ENGINEERING_CONFIGURED,
        confidence=0.98,
    )

    # Hard & soft constraints
    plant.constraints["C_B1_OVERFLOW"] = ConstraintRecord(
        constraint_id="C_B1_OVERFLOW",
        node_or_edge_id="B1",
        metric="occupancy_max",
        limit_value=40.0,
        severity=ConstraintSeverity.HARD,
        source="buffer_physical_capacity",
        risk_tolerance_eps=0.05,
    )
    plant.constraints["C_B1_STARVE"] = ConstraintRecord(
        constraint_id="C_B1_STARVE",
        node_or_edge_id="B1",
        metric="occupancy_min",
        limit_value=0.0,
        severity=ConstraintSeverity.HARD,
        source="downstream_starvation_interlock",
        risk_tolerance_eps=0.05,
    )
    plant.constraints["C_M3_RATE"] = ConstraintRecord(
        constraint_id="C_M3_RATE",
        node_or_edge_id="M3",
        metric="rate_max",
        limit_value=8.0,
        severity=ConstraintSeverity.HARD,
        source="equipment_rating",
        risk_tolerance_eps=0.05,
    )
    plant.constraints["C_C2_CAP"] = ConstraintRecord(
        constraint_id="C_C2_CAP",
        node_or_edge_id="E_M1_M3_C2",
        metric="edge_flow_max",
        limit_value=6.0,
        severity=ConstraintSeverity.HARD,
        source="conveyor_rating",
        risk_tolerance_eps=0.05,
    )
    plant.constraints["C_AIR_MAX"] = ConstraintRecord(
        constraint_id="C_AIR_MAX",
        node_or_edge_id="U_AIR",
        metric="util_max",
        limit_value=90.0,
        severity=ConstraintSeverity.HARD,
        source="utility_safety_limit",
        risk_tolerance_eps=0.05,
    )

    # Candidate containment actions (Table 5 & Section 10.5)
    plant.actions["ACT_SLOW_M1"] = ActionRecord(
        action_id="ACT_SLOW_M1",
        name="Slow M1 from 10 to 8 units/min",
        action_type=ActionType.SLOWDOWN,
        target_nodes=["M1"],
        decision_delay=DelayDist(1.0, 1.0 * d_scale),
        actuation_delay=DelayDist(0.5, 0.5 * d_scale),
        response_delay=DelayDist(3.0, 3.0 * d_scale),
        safety_margin=2.0,
        approved=True,
        params={"machine_rate_targets": {"M1": 8.0}},
        fallback_action_ids=["ACT_HOLD_M1"],
        adverse_scenarios=[
            AdverseScenarioSpec(
                scenario_id="ADV_SLOW_HALF_EFFECT",
                description="Slowdown achieves only 50% of nominal reduction (M1 settles at 9.0 u/min)",
                effectiveness_factor=0.5,
                extra_response_delay=0.0,
                detection_lag_after_nominal=1.0,
                use_no_action_fallback_ref=False,
            )
        ],
        throughput_loss_rate=2.0,
        operational_cost=1.0,
        shared_resource="operator_1",
    )

    plant.actions["ACT_HOLD_M1"] = ActionRecord(
        action_id="ACT_HOLD_M1",
        name="Controlled hold of M1 (<= 2.0 min) + staged restart at 8 u/min",
        action_type=ActionType.CONTROLLED_HOLD,
        target_nodes=["M1"],
        decision_delay=DelayDist(1.0, 1.0 * d_scale),
        actuation_delay=DelayDist(0.2, 0.2 * d_scale),
        response_delay=DelayDist(0.5, 0.5 * d_scale),
        safety_margin=2.0,
        approved=True,
        max_duration=1.5,  # Strictly within <= 2.0 min limit to avoid M2 starvation across 95th-pct rates
        params={"staged_restart_rate": {"M1": "match:M2"}},
        fallback_action_ids=[],  # Terminal safe fallback with staged restart
        adverse_scenarios=[],
        throughput_loss_rate=5.0,
        operational_cost=4.0,
        shared_resource="operator_1",
    )

    plant.actions["ACT_ALT_ROUTE_C2"] = ActionRecord(
        action_id="ACT_ALT_ROUTE_C2",
        name=f"Alternate route: divert {divert_flow:.1f} u/min of M1 to M3 via C2",
        action_type=ActionType.ALTERNATE_ROUTE,
        target_nodes=["M1", "M3"],
        decision_delay=DelayDist(1.0, 1.0 * d_scale),
        actuation_delay=DelayDist(2.0, 2.0 * d_scale),
        response_delay=DelayDist(6.0, 6.0 * d_scale),
        safety_margin=2.0,
        approved=True,
        activate_edges=["E_M1_M3_C2"],
        params={
            "divert_edge_id": "E_M1_M3_C2",
            "divert_flow": divert_flow,
            "divert_from_buffer": "B1",
            "divert_to_machine": "M3",
        },
        fallback_action_ids=["ACT_HOLD_M1"],
        adverse_scenarios=[
            AdverseScenarioSpec(
                scenario_id="ADV_C2_DELAYED_STAB",
                description=f"C2 takes +{c2_adverse_extra_delay:.1f} min extra to stabilise",
                effectiveness_factor=1.0,
                extra_response_delay=c2_adverse_extra_delay,
                detection_lag_after_nominal=1.0,
                use_no_action_fallback_ref=True,  # Conservative no-action reference before C2 stabilises
            )
        ],
        throughput_loss_rate=0.0,  # Zero throughput loss makes it seductive to naive/local planners!
        operational_cost=2.0,
        shared_resource="gate_C2",
    )

    return plant


def build_multistage_plant(n_stages: int = 4, seed: int = 7) -> PlantGraph:
    """
    Build a larger multi-stage connected manufacturing network (for scalability
    and time-expanded cut-analysis validation in Stage I).
    """
    rng = np.random.default_rng(seed)
    plant = PlantGraph(plant_id=f"MULTISTAGE_{n_stages}_LINE", production_config="high_volume")

    for i in range(1, n_stages + 1):
        mid = f"M{i}"
        is_fault = (i == n_stages)
        plant.machines[mid] = MachineNode(
            node_id=mid,
            name=f"Station {mid}",
            operating_state="degraded" if is_fault else "running",
            nominal_capacity=10.0,
            current_rate=7.6 if is_fault else 10.0,
            rate_std=0.35 if is_fault else 0.05,
            hard_rate_limit=12.0,
            utility_draw_per_unit=2.0,
        )
        if i < n_stages:
            bid = f"B{i}"
            plant.buffers[bid] = BufferNode(
                node_id=bid,
                name=f"Buffer {bid}",
                occupancy=float(rng.uniform(10.0, 18.0)),
                max_capacity=40.0,
                min_safe_level=0.0,
            )
            plant.edges[f"E_{mid}_{bid}"] = DependencyEdge(
                edge_id=f"E_{mid}_{bid}",
                source=mid,
                target=bid,
                edge_type=EdgeType.MATERIAL,
                capacity=12.0,
                delay=DelayDist(0.5, 0.05),
                active=True,
            )
            plant.edges[f"E_{bid}_M{i+1}"] = DependencyEdge(
                edge_id=f"E_{bid}_M{i+1}",
                source=bid,
                target=f"M{i+1}",
                edge_type=EdgeType.MATERIAL,
                capacity=12.0,
                delay=DelayDist(0.5, 0.05),
                active=True,
            )
            plant.constraints[f"C_{bid}_MAX"] = ConstraintRecord(
                constraint_id=f"C_{bid}_MAX",
                node_or_edge_id=bid,
                metric="occupancy_max",
                limit_value=40.0,
                severity=ConstraintSeverity.HARD,
            )
            plant.constraints[f"C_{bid}_MIN"] = ConstraintRecord(
                constraint_id=f"C_{bid}_MIN",
                node_or_edge_id=bid,
                metric="occupancy_min",
                limit_value=0.0,
                severity=ConstraintSeverity.HARD,
            )

    # Add shared utility
    plant.utilities["U_PWR"] = UtilityNode(
        node_id="U_PWR",
        name="Shared Main Power Bus",
        supply_capacity=100.0,
        current_utilisation=68.0,
        hard_limit=92.0,
        consuming_nodes=[f"M{i}" for i in range(1, n_stages + 1)],
    )
    plant.constraints["C_PWR_MAX"] = ConstraintRecord(
        constraint_id="C_PWR_MAX",
        node_or_edge_id="U_PWR",
        metric="util_max",
        limit_value=92.0,
        severity=ConstraintSeverity.HARD,
    )

    # Add coordinated upstream slowdown & hold actions so upstream buffers B1..B_{n-2} don't overflow
    last_upstream = f"M{n_stages - 1}"
    all_upstream = [f"M{j}" for j in range(1, n_stages)]
    for i in range(1, n_stages):
        mid = f"M{i}"
        upstream_to_slow = {f"M{j}": 7.6 for j in range(1, i + 1)}
        plant.actions[f"ACT_SLOW_{mid}"] = ActionRecord(
            action_id=f"ACT_SLOW_{mid}",
            name=f"Coordinated slowdown up to {mid} (7.6 u/min)",
            action_type=ActionType.SLOWDOWN,
            target_nodes=[mid],
            decision_delay=DelayDist(1.0, 0.1),
            actuation_delay=DelayDist(0.5, 0.05),
            response_delay=DelayDist(2.5, 0.25),
            safety_margin=1.5,
            params={"machine_rate_targets": upstream_to_slow},
            fallback_action_ids=[f"ACT_HOLD_{last_upstream}"],
            adverse_scenarios=[
                AdverseScenarioSpec(
                    scenario_id=f"ADV_SLOW_{mid}_HALF",
                    description="Partial slowdown (50%)",
                    effectiveness_factor=0.5,
                    detection_lag_after_nominal=1.0,
                )
            ],
            throughput_loss_rate=2.4,
            operational_cost=1.0 + 0.2 * (n_stages - i),
        )
    plant.actions[f"ACT_HOLD_{last_upstream}"] = ActionRecord(
        action_id=f"ACT_HOLD_{last_upstream}",
        name=f"Coordinated controlled hold up to {last_upstream}",
        action_type=ActionType.CONTROLLED_HOLD,
        target_nodes=all_upstream,
        decision_delay=DelayDist(0.8, 0.08),
        actuation_delay=DelayDist(0.2, 0.02),
        response_delay=DelayDist(0.4, 0.04),
        safety_margin=1.5,
        max_duration=1.2,
        params={"staged_restart_rate": {m: f"match:M{n_stages}" for m in all_upstream}},
        throughput_loss_rate=5.0,
        operational_cost=4.0,
    )

    return plant


@dataclass
class BenchmarkScenario:
    scenario_id: str
    category: str
    plant: PlantGraph
    initiating_node: str
    true_m2_rate: float
    adverse_occurs_in_reality: bool
    relevant_constraints: List[str]


def generate_benchmark_scenarios(n_scenarios: int = 50, seed: int = 2026) -> List[BenchmarkScenario]:
    """
    Generate a reproducible suite of synthetic industrial cascade scenarios spanning:
      - mild_drift: moderate M2 slowdown, safe recovery options exist
      - recoverability_trap: alternate route looks immediately feasible & zero throughput loss,
        but adverse delayed stabilisation happens -> dead end without recoverability gate!
      - utility_overload: alternate route pushes shared compressed air > 90% hard limit
      - m3_capacity_overload: alternate route pushes M3 > 8.0 u/min hard limit
      - tight_deadline: high initial buffer occupancy requiring urgent/fast hold action
    """
    rng = np.random.default_rng(seed)
    categories = [
        "mild_drift",
        "recoverability_trap",
        "utility_overload",
        "m3_capacity_overload",
        "tight_deadline",
    ]
    scenarios: List[BenchmarkScenario] = []

    for i in range(n_scenarios):
        cat = categories[i % len(categories)]
        if cat == "mild_drift":
            m2_mean = float(rng.uniform(7.8, 8.4))
            b1_occ = float(rng.uniform(10.0, 15.0))
            m3_load = float(rng.uniform(4.8, 5.3))
            air_util = float(rng.uniform(65.0, 72.0))
            divert = 2.4
            adv_real = bool(rng.random() < 0.35)
        elif cat == "recoverability_trap":
            m2_mean = float(rng.uniform(7.8, 8.1))
            b1_occ = float(rng.uniform(6.5, 9.0))      # Open window for alt route, but delayed C2 traps it!
            m3_load = float(rng.uniform(5.0, 5.3))
            air_util = float(rng.uniform(66.0, 72.0))
            divert = 2.6
            adv_real = True  # Adverse stabilisation delay actually happens in reality
        elif cat == "utility_overload":
            m2_mean = float(rng.uniform(7.8, 8.2))
            b1_occ = float(rng.uniform(6.5, 9.0))
            m3_load = float(rng.uniform(4.8, 5.2))
            air_util = float(rng.uniform(81.5, 84.5))  # +2.6 * 4.0 = +10.4% -> exceeds 90% hard limit!
            divert = 2.6
            adv_real = False
        elif cat == "m3_capacity_overload":
            m2_mean = float(rng.uniform(7.8, 8.2))
            b1_occ = float(rng.uniform(6.5, 9.0))
            m3_load = float(rng.uniform(5.7, 6.2))     # +2.6 -> 8.3-8.8 > 8.0 hard limit!
            air_util = float(rng.uniform(66.0, 72.0))
            divert = 2.6
            adv_real = False
        else:  # tight_deadline
            m2_mean = float(rng.uniform(7.2, 7.7))
            b1_occ = float(rng.uniform(22.0, 26.0))    # Very small headroom -> slowdown expired, hold still open
            m3_load = float(rng.uniform(5.0, 5.4))
            air_util = float(rng.uniform(68.0, 74.0))
            divert = 2.6
            adv_real = bool(rng.random() < 0.5)

        plant = build_worked_example_plant(
            stochastic_delays=True,
            m2_rate_mean=m2_mean,
            m2_rate_std=0.33,
            b1_init_occ=b1_occ,
            m3_init_load=m3_load,
            air_init_util=air_util,
            divert_flow=divert,
            c2_adverse_extra_delay=3.0,
        )
        # Draw realized true M2 rate from estimation distribution
        true_m2 = float(np.clip(rng.normal(m2_mean, 0.33), 5.5, 9.8))

        scenarios.append(
            BenchmarkScenario(
                scenario_id=f"SCEN_{i+1:02d}_{cat.upper()}",
                category=cat,
                plant=plant,
                initiating_node="M2",
                true_m2_rate=true_m2,
                adverse_occurs_in_reality=adv_real,
                relevant_constraints=["C_B1_OVERFLOW"],
            )
        )
    return scenarios
