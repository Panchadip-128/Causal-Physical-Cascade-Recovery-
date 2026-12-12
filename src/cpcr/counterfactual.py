"""
Layers F & G:
  - Layer F: Graph-Mutating Counterfactual Network Evaluator (Section 9.2)
  - Layer G: Hard-Constraint Feasibility Gate & Recoverability (Fallback-Reachability) Check (Section 9.4 & 11)
  - Coupled-Window Compound Plan Evaluator (Section 9.3)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from .schema import ActionRecord, ActionType, ConstraintSeverity, PlantGraph
from .propagator import HybridPropagator, TrajectoryEnsemble
from .deadlines import DeadlineCalculator, InterventionWindow, WindowStatus
from .cut_generator import CompoundPlan


@dataclass
class AdverseOutcomeResult:
    scenario_id: str
    description: str
    t_detect_min: float
    fallback_action_id: Optional[str]
    fallback_latest_start_min: float
    fallback_post_feasible: bool
    recoverable: bool
    reason: str


@dataclass
class SecondaryEffectsSummary:
    peak_buffer_occupancy: Dict[str, float] = field(default_factory=dict)
    min_buffer_occupancy: Dict[str, float] = field(default_factory=dict)
    peak_machine_rate: Dict[str, float] = field(default_factory=dict)
    peak_utility_util: Dict[str, float] = field(default_factory=dict)
    peak_edge_flow: Dict[str, float] = field(default_factory=dict)
    mutated_edges_activated: List[str] = field(default_factory=list)
    mutated_edges_deactivated: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class CandidateEvaluation:
    action_id: str
    action_name: str
    structure_derived: bool
    window: InterventionWindow
    immediate_feasible: bool
    hard_violation_prob: float
    violated_constraints: List[str]
    recoverable: bool
    adverse_results: List[AdverseOutcomeResult]
    secondary_effects: SecondaryEffectsSummary
    admissible: bool
    rejection_reasons: List[str]
    min_fallback_margin_min: float
    throughput_loss_rate: float
    operational_cost: float


@dataclass
class CompoundPlanEvaluation:
    plan_id: str
    description: str
    action_ids: List[str]
    step_latest_starts: Dict[str, float]
    coupled_feasible: bool
    hard_violation_prob: float
    reason: str


class CounterfactualEvaluator:
    """
    Executes graph-mutating counterfactual simulations, hard-constraint gating,
    and adverse-outcome recoverability verification.
    """

    def __init__(
        self,
        propagator: HybridPropagator,
        deadline_calc: DeadlineCalculator,
        hard_viol_prob_bound: float = 0.05,
        enable_graph_mutation: bool = True,
        enable_recoverability: bool = True,
    ) -> None:
        self.propagator = propagator
        self.deadline_calc = deadline_calc
        self.hard_viol_prob_bound = hard_viol_prob_bound
        self.enable_graph_mutation = enable_graph_mutation
        self.enable_recoverability = enable_recoverability

    def _build_action_schedule(
        self,
        plant: PlantGraph,
        action: ActionRecord,
        start_time_min: float,
        rng: np.random.Generator,
        effectiveness_factor: float = 1.0,
        extra_response_delay: float = 0.0,
    ) -> Tuple[PlantGraph, List[Dict]]:
        """
        Mutate a cloned PlantGraph (activating/deactivating edges) and build
        the vectorized schedule dict for HybridPropagator.
        """
        mutated = plant.clone()

        if self.enable_graph_mutation:
            for eid in action.activate_edges:
                if eid in mutated.edges:
                    mutated.edges[eid].active = True
            for eid in action.deactivate_edges:
                if eid in mutated.edges:
                    mutated.edges[eid].active = False

        N = self.propagator.n_samples
        eff_delays = action.total_delay_samples(rng, N) + extra_response_delay
        eff_times = start_time_min + eff_delays

        sched_item: Dict = {
            "effective_times": eff_times,
            "machine_rate_targets": {},
            "machine_rate_deltas": {},
            "utility_delta": dict(action.params.get("utility_delta", {})),
        }

        if action.action_type == ActionType.SLOWDOWN:
            for mid, target_r in action.params.get("machine_rate_targets", {}).items():
                if mid in mutated.machines:
                    base_r = mutated.machines[mid].current_rate
                    # Apply partial effectiveness: effective_r = base - eff*(base - target)
                    eff_target = base_r - effectiveness_factor * (base_r - target_r)
                    sched_item["machine_rate_targets"][mid] = eff_target

        elif action.action_type == ActionType.CONTROLLED_HOLD:
            for mid in action.target_nodes:
                if mid in mutated.machines:
                    sched_item["machine_rate_targets"][mid] = 0.0
            if action.max_duration is not None:
                sched_item["end_times"] = eff_times + action.max_duration
                restart_r = action.params.get("staged_restart_rate", {})
                if restart_r:
                    sched_item["post_end_rate"] = restart_r

        elif action.action_type == ActionType.ALTERNATE_ROUTE:
            div_flow = float(action.params.get("divert_flow", 0.0)) * effectiveness_factor
            sched_item["divert_edge_id"] = action.params.get("divert_edge_id")
            sched_item["divert_flow"] = div_flow
            sched_item["divert_from_buffer"] = action.params.get("divert_from_buffer")
            if self.enable_graph_mutation:
                # Full graph-mutating counterfactual: propagates diverted load to M3 and shared utility
                sched_item["divert_to_machine"] = action.params.get("divert_to_machine")
            else:
                # Static-graph ablation (-Element 5): models local buffer relief only,
                # ignoring newly activated edge load transfer onto M3 and shared utility
                sched_item["divert_to_machine"] = None

        elif action.action_type == ActionType.ISOLATION:
            for mid in action.target_nodes:
                if mid in mutated.machines:
                    sched_item["machine_rate_targets"][mid] = 0.0

        elif action.action_type == ActionType.LOAD_REDISTRIBUTION:
            for mid, delta in action.params.get("machine_rate_deltas", {}).items():
                sched_item["machine_rate_deltas"][mid] = delta * effectiveness_factor

        return mutated, [sched_item]

    @staticmethod
    def _summarize_secondary_effects(
        plant: PlantGraph,
        action: ActionRecord,
        ens: TrajectoryEnsemble,
        pessimistic_q: float = 0.95,
    ) -> SecondaryEffectsSummary:
        sec = SecondaryEffectsSummary(
            mutated_edges_activated=list(action.activate_edges),
            mutated_edges_deactivated=list(action.deactivate_edges),
        )
        for bid, arr in ens.buffer_occupancy.items():
            # Pessimistic peak (95th percentile of max over trajectory)
            sec.peak_buffer_occupancy[bid] = float(np.quantile(np.max(arr, axis=1), pessimistic_q))
            sec.min_buffer_occupancy[bid] = float(np.quantile(np.min(arr, axis=1), 1.0 - pessimistic_q))
        for mid, arr in ens.machine_rate.items():
            sec.peak_machine_rate[mid] = float(np.quantile(np.max(arr, axis=1), pessimistic_q))
        for uid, arr in ens.utility_util.items():
            sec.peak_utility_util[uid] = float(np.quantile(np.max(arr, axis=1), pessimistic_q))
        for eid, arr in ens.edge_flow.items():
            if np.max(arr) > 0:
                sec.peak_edge_flow[eid] = float(np.quantile(np.max(arr, axis=1), pessimistic_q))

        # Generate concise engineering notes
        for mid, peak in sec.peak_machine_rate.items():
            if mid in plant.machines and mid not in action.target_nodes:
                m = plant.machines[mid]
                if peak > m.current_rate + 0.05:
                    headroom = m.hard_rate_limit - peak
                    sec.notes.append(
                        f"{mid} load rises to {peak:.2f}/{m.hard_rate_limit:.1f} u/min (headroom {headroom:.2f})"
                    )
        for uid, peak in sec.peak_utility_util.items():
            if uid in plant.utilities:
                u = plant.utilities[uid]
                if peak > u.current_utilisation + 0.5:
                    sec.notes.append(f"{uid} rises to {peak:.1f}% (hard limit {u.hard_limit:.1f}%)")
        return sec

    def evaluate_candidate(
        self,
        plant: PlantGraph,
        action: ActionRecord,
        baseline_ensemble: TrajectoryEnsemble,
        initiating_node: str,
        relevant_constraint_ids: Optional[List[str]] = None,
        conformal_offset_min: float = 0.0,
        data_confidence: float = 1.0,
        uncertainty_multiplier: float = 1.0,
        eval_start_time_min: Optional[float] = None,
        seed: int = 100,
    ) -> CandidateEvaluation:
        """
        Full Layer D + F + G evaluation of a single candidate action.
        """
        rng = np.random.default_rng(seed)

        # Layer D: Chance-constrained latest feasible start time
        window = self.deadline_calc.compute_window(
            action=action,
            ensemble=baseline_ensemble,
            relevant_constraint_ids=relevant_constraint_ids,
            conformal_offset_min=conformal_offset_min,
            data_confidence=data_confidence,
            rng=rng,
        )

        rejection_reasons: List[str] = []
        if window.status == WindowStatus.EXPIRED_OR_INDETERMINATE:
            rejection_reasons.append(
                f"Intervention window expired or indeterminate (latest_start={window.latest_start_min:.2f} min)"
            )

        # Choose start time for counterfactual simulation:
        # Default: start now (t=0.0) unless specified (e.g. testing at latest_start)
        start_t = 0.0 if eval_start_time_min is None else eval_start_time_min

        # Layer F: Nominal graph-mutating counterfactual trajectory
        mutated_plant, sched = self._build_action_schedule(
            plant=plant,
            action=action,
            start_time_min=start_t,
            rng=rng,
            effectiveness_factor=1.0,
            extra_response_delay=0.0,
        )
        nom_ens = self.propagator.simulate(
            plant=mutated_plant,
            initiating_node=initiating_node,
            action_schedule=sched,
            uncertainty_multiplier=uncertainty_multiplier,
            rng=np.random.default_rng(seed + 1),
        )

        sec_effects = self._summarize_secondary_effects(plant, action, nom_ens)

        # Layer G (part 1): Hard-constraint feasibility gate along full trajectory
        violated_cids = [
            cid for cid, p in nom_ens.hard_violation_prob.items()
            if p > self.hard_viol_prob_bound
        ]
        immediate_feasible = (nom_ens.any_hard_violation_prob <= self.hard_viol_prob_bound) and (len(violated_cids) == 0)
        if not immediate_feasible:
            rejection_reasons.append(
                f"Hard constraint violation along trajectory: {violated_cids} "
                f"(P_viol={nom_ens.any_hard_violation_prob:.3f} > {self.hard_viol_prob_bound})"
            )

        # Layer G (part 2): Recoverability (fallback-reachability) check under adverse scenarios
        adverse_results: List[AdverseOutcomeResult] = []
        min_fb_margin = float("inf")
        recoverable = True

        if self.enable_recoverability and action.adverse_scenarios:
            for idx, adv in enumerate(action.adverse_scenarios):
                # Earliest time shortfall is observable:
                # start_t + nominal_effective_delay + detection_lag
                t_detect = start_t + action.nominal_effective_delay() + adv.detection_lag_after_nominal

                # Simulate adverse trajectory
                adv_plant, adv_sched = self._build_action_schedule(
                    plant=plant,
                    action=action,
                    start_time_min=start_t,
                    rng=np.random.default_rng(seed + 10 + idx),
                    effectiveness_factor=adv.effectiveness_factor,
                    extra_response_delay=adv.extra_response_delay,
                )
                adv_ens = self.propagator.simulate(
                    plant=adv_plant,
                    initiating_node=initiating_node,
                    action_schedule=adv_sched,
                    uncertainty_multiplier=uncertainty_multiplier,
                    rng=np.random.default_rng(seed + 20 + idx),
                )

                # Test all linked plant-approved fallback actions
                best_fb_id: Optional[str] = None
                best_fb_latest: float = -float("inf")
                best_fb_feasible = False
                best_fb_ok = False

                for fb_id in action.fallback_action_ids:
                    if fb_id not in plant.actions:
                        continue
                    fb_action = plant.actions[fb_id]
                    if not fb_action.approved:
                        continue

                    # Reference ensemble for fallback deadline:
                    # If adverse scenario is delayed stabilisation (action hasn't taken effect),
                    # use conservative baseline crossing; otherwise use the adverse trajectory crossing.
                    ref_ens = baseline_ensemble if adv.use_no_action_fallback_ref else adv_ens
                    fb_win = self.deadline_calc.compute_window(
                        action=fb_action,
                        ensemble=ref_ens,
                        relevant_constraint_ids=relevant_constraint_ids,
                        conformal_offset_min=conformal_offset_min,
                        data_confidence=data_confidence,
                        rng=np.random.default_rng(seed + 30 + idx),
                    )
                    fb_latest = fb_win.latest_start_min

                    # Also check post-fallback trajectory feasibility if started at t_detect
                    fb_ok_time = t_detect <= fb_latest + 1e-6
                    fb_post_feasible = False
                    if fb_ok_time:
                        fb_plant, fb_sched = self._build_action_schedule(
                            plant=adv_plant,
                            action=fb_action,
                            start_time_min=t_detect,
                            rng=np.random.default_rng(seed + 40 + idx),
                        )
                        combined_sched = adv_sched + fb_sched
                        fb_ens = self.propagator.simulate(
                            plant=fb_plant,
                            initiating_node=initiating_node,
                            action_schedule=combined_sched,
                            uncertainty_multiplier=uncertainty_multiplier,
                            rng=np.random.default_rng(seed + 50 + idx),
                        )
                        fb_post_feasible = fb_ens.any_hard_violation_prob <= self.hard_viol_prob_bound

                    if fb_latest > best_fb_latest:
                        best_fb_id = fb_id
                        best_fb_latest = fb_latest
                        best_fb_feasible = fb_post_feasible
                        best_fb_ok = fb_ok_time and fb_post_feasible

                margin = best_fb_latest - t_detect
                min_fb_margin = min(min_fb_margin, margin)

                if best_fb_ok:
                    reason = (
                        f"Recoverable via {best_fb_id}: detected at {t_detect:.2f} min <= "
                        f"fallback deadline {best_fb_latest:.2f} min (margin +{margin:.2f} min)"
                    )
                else:
                    recoverable = False
                    if t_detect > best_fb_latest:
                        reason = (
                            f"NON-RECOVERABLE in '{adv.scenario_id}': shortfall detected at {t_detect:.2f} min > "
                            f"fallback ({best_fb_id}) deadline {best_fb_latest:.2f} min (missed by {-margin:.2f} min)"
                        )
                    else:
                        reason = (
                            f"NON-RECOVERABLE in '{adv.scenario_id}': fallback {best_fb_id} "
                            f"post-fallback trajectory violates hard constraints"
                        )
                    rejection_reasons.append(reason)

                adverse_results.append(
                    AdverseOutcomeResult(
                        scenario_id=adv.scenario_id,
                        description=adv.description,
                        t_detect_min=t_detect,
                        fallback_action_id=best_fb_id,
                        fallback_latest_start_min=best_fb_latest,
                        fallback_post_feasible=best_fb_feasible,
                        recoverable=best_fb_ok,
                        reason=reason,
                    )
                )
        else:
            min_fb_margin = 0.0

        admissible = (
            window.status != WindowStatus.EXPIRED_OR_INDETERMINATE
            and immediate_feasible
            and (recoverable if self.enable_recoverability else True)
        )

        return CandidateEvaluation(
            action_id=action.action_id,
            action_name=action.name,
            structure_derived=action.structure_derived,
            window=window,
            immediate_feasible=immediate_feasible,
            hard_violation_prob=nom_ens.any_hard_violation_prob,
            violated_constraints=violated_cids,
            recoverable=recoverable,
            adverse_results=adverse_results,
            secondary_effects=sec_effects,
            admissible=admissible,
            rejection_reasons=rejection_reasons,
            min_fallback_margin_min=min_fb_margin,
            throughput_loss_rate=action.throughput_loss_rate,
            operational_cost=action.operational_cost,
        )

    def evaluate_compound_plan(
        self,
        plant: PlantGraph,
        plan: CompoundPlan,
        baseline_ensemble: TrajectoryEnsemble,
        initiating_node: str,
        relevant_constraint_ids: Optional[List[str]] = None,
        seed: int = 500,
    ) -> CompoundPlanEvaluation:
        """
        Section 9.3: Coupled-window evaluation of an ordered plan (A then B).
        Recomputes B's latest start on post-A trajectory and tightens A's deadline
        if A must complete or release a shared resource before B can start.
        """
        if len(plan.action_ids) < 2:
            return CompoundPlanEvaluation(
                plan_id=plan.plan_id,
                description=plan.description,
                action_ids=plan.action_ids,
                step_latest_starts={},
                coupled_feasible=False,
                hard_violation_prob=1.0,
                reason="Compound plan requires >= 2 actions",
            )

        rng = np.random.default_rng(seed)
        a1 = plant.actions[plan.action_ids[0]]
        a2 = plant.actions[plan.action_ids[1]]

        # Step 1 window on baseline
        w1 = self.deadline_calc.compute_window(
            a1, baseline_ensemble, relevant_constraint_ids=relevant_constraint_ids, rng=rng
        )
        if w1.status == WindowStatus.EXPIRED_OR_INDETERMINATE:
            return CompoundPlanEvaluation(
                plan_id=plan.plan_id,
                description=plan.description,
                action_ids=plan.action_ids,
                step_latest_starts={a1.action_id: w1.latest_start_min},
                coupled_feasible=False,
                hard_violation_prob=1.0,
                reason=f"Step 1 ({a1.action_id}) window expired",
            )

        # Simulate post-A1 trajectory (starting A1 at t=0)
        p1, sched1 = self._build_action_schedule(plant, a1, start_time_min=0.0, rng=rng)
        ens_post_a1 = self.propagator.simulate(
            p1, initiating_node=initiating_node, action_schedule=sched1, rng=np.random.default_rng(seed + 1)
        )

        # Recompute Step 2 window on post-A1 trajectory
        w2 = self.deadline_calc.compute_window(
            a2, ens_post_a1, relevant_constraint_ids=relevant_constraint_ids, rng=np.random.default_rng(seed + 2)
        )

        # Coupled tightening: if A1 and A2 share a resource or A1 must finish before A2 starts
        a1_exec = a1.nominal_effective_delay() + (a1.max_duration or 0.0)
        shared_conflict = (a1.shared_resource is not None) and (a1.shared_resource == a2.shared_resource)
        if shared_conflict or a1.action_type == ActionType.CONTROLLED_HOLD:
            # A1 must finish before A2's latest start => latest_start(A1) <= latest_start(A2) - a1_exec
            coupled_a1_latest = min(w1.latest_start_min, w2.latest_start_min - a1_exec)
        else:
            coupled_a1_latest = w1.latest_start_min

        a2_start = a1.nominal_effective_delay() + (a1.max_duration or 0.0) if a1.max_duration else 0.5
        if coupled_a1_latest < 0.0 or w2.latest_start_min < a2_start:
            return CompoundPlanEvaluation(
                plan_id=plan.plan_id,
                description=plan.description,
                action_ids=plan.action_ids,
                step_latest_starts={a1.action_id: coupled_a1_latest, a2.action_id: w2.latest_start_min},
                coupled_feasible=False,
                hard_violation_prob=1.0,
                reason=(
                    f"Coupled window infeasible: A1 latest={coupled_a1_latest:.2f}, "
                    f"A2 latest={w2.latest_start_min:.2f}, required A2 start={a2_start:.2f}"
                ),
            )

        # Simulate combined ordered sequence (A1 then A2)
        p2, sched2 = self._build_action_schedule(p1, a2, start_time_min=a2_start, rng=np.random.default_rng(seed + 3))
        ens_seq = self.propagator.simulate(
            p2, initiating_node=initiating_node, action_schedule=sched1 + sched2, rng=np.random.default_rng(seed + 4)
        )
        feasible = ens_seq.any_hard_violation_prob <= self.hard_viol_prob_bound

        return CompoundPlanEvaluation(
            plan_id=plan.plan_id,
            description=plan.description,
            action_ids=plan.action_ids,
            step_latest_starts={a1.action_id: coupled_a1_latest, a2.action_id: w2.latest_start_min},
            coupled_feasible=feasible,
            hard_violation_prob=ens_seq.any_hard_violation_prob,
            reason=(
                f"Coupled sequence feasible (P_viol={ens_seq.any_hard_violation_prob:.3f}); "
                f"A1 latest={coupled_a1_latest:.2f} min, A2 latest={w2.latest_start_min:.2f} min"
                if feasible
                else f"Combined sequence violates hard constraints (P_viol={ens_seq.any_hard_violation_prob:.3f})"
            ),
        )
