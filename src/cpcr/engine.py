"""
Layer H: Lexicographic Safety-First Ranking, Operator Explanation, Abstention/Safe-State Escalation,
Module I: Change-Controlled Execution-Delay Learning,
Module J: Shadow-Mode Conformal Calibration,
and the 9-step Decision Cycle (Section 9.8).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np

from .schema import ActionRecord, PlantGraph
from .ingestion import DataQualityReport, TelemetryIngestor, TelemetrySample
from .propagator import HybridPropagator, TrajectoryEnsemble
from .deadlines import DeadlineCalculator
from .cut_generator import CutElement, TimeExpandedCutGenerator
from .counterfactual import CandidateEvaluation, CompoundPlanEvaluation, CounterfactualEvaluator


@dataclass
class ChangeLogEntry:
    version: int
    timestamp: str
    action_id: str
    old_mean: float
    new_mean: float
    old_std: float
    new_std: float
    approved_by: str
    note: str


class DelayLearner:
    """
    Module I: Execution-delay learning under engineering change control.
    Updates action delay distributions from observed operator-approved outcomes.
    Never modifies hard safety constraints.
    """

    def __init__(self, alpha_ewma: float = 0.25) -> None:
        self.alpha_ewma = alpha_ewma
        self.observations: Dict[str, List[float]] = {}
        self.change_log: List[ChangeLogEntry] = []
        self._version = 0

    def record_and_update(
        self,
        plant: PlantGraph,
        action_id: str,
        observed_response_delay_min: float,
        approved_by: str = "plant_engineer_review",
    ) -> Optional[ChangeLogEntry]:
        if action_id not in plant.actions:
            return None
        act = plant.actions[action_id]
        old_mean = act.response_delay.mean
        old_std = act.response_delay.std

        hist = self.observations.setdefault(action_id, [])
        hist.append(observed_response_delay_min)

        new_mean = (1.0 - self.alpha_ewma) * old_mean + self.alpha_ewma * observed_response_delay_min
        if len(hist) >= 3:
            new_std = float(np.std(hist, ddof=1))
        else:
            new_std = max(old_std, 0.1 * new_mean)

        act.response_delay.mean = new_mean
        act.response_delay.std = new_std
        self._version += 1

        entry = ChangeLogEntry(
            version=self._version,
            timestamp=datetime.now().isoformat(timespec="seconds"),
            action_id=action_id,
            old_mean=old_mean,
            new_mean=new_mean,
            old_std=old_std,
            new_std=new_std,
            approved_by=approved_by,
            note="Updated response delay distribution under change control (hard limits untouched).",
        )
        self.change_log.append(entry)
        return entry


class ShadowCalibrator:
    """
    Module J: Shadow-mode conformal calibration (without actuation).
    Compares predicted T_cross against observed no-action T_cross in shadow mode
    to compute a finite-sample conformal offset guaranteeing coverage >= 1 - eps.
    """

    def __init__(self) -> None:
        self.residuals: List[float] = []  # predicted_pessimistic - observed_actual (positive = optimistic error)

    def record_shadow_observation(self, predicted_t_cross: float, observed_t_cross: float) -> None:
        # Non-conformity score: how much earlier the real crossing happened than predicted
        score = predicted_t_cross - observed_t_cross
        self.residuals.append(float(score))

    def conformal_offset(self, eps: float = 0.05) -> float:
        """
        Split-conformal (1 - eps) quantile of positive under-estimation errors.
        Returns non-negative minutes to subtract from latest_start for guaranteed coverage.
        """
        if len(self.residuals) < 5:
            return 0.0
        n = len(self.residuals)
        level = min(1.0, np.ceil((n + 1) * (1.0 - eps)) / n)
        q = float(np.quantile(self.residuals, level, method="higher"))
        return max(0.0, q)


@dataclass
class DecisionRecommendation:
    plant_id: str
    initiating_node: str
    advisory_only: bool
    abstained: bool
    escalation_message: Optional[str]
    data_quality: DataQualityReport
    propagation_path: List[str]
    t_cross_median_min: float
    t_cross_pessimistic_min: float
    cut_elements: List[CutElement]
    ranked_admissible: List[CandidateEvaluation]
    rejected_candidates: List[CandidateEvaluation]
    compound_plans: List[CompoundPlanEvaluation]
    conformal_offset_min: float


class RecoveryDecisionEngine:
    """
    Complete 9-step Causal-Physical Cascade Recovery Decision Engine (Layers A-H + Modules I-J).
    Advisory-only: outputs ranked, explainable recommendations without issuing PLC/SCADA commands.
    """

    def __init__(
        self,
        ingestor: Optional[TelemetryIngestor] = None,
        propagator: Optional[HybridPropagator] = None,
        deadline_calc: Optional[DeadlineCalculator] = None,
        cut_gen: Optional[TimeExpandedCutGenerator] = None,
        evaluator: Optional[CounterfactualEvaluator] = None,
        delay_learner: Optional[DelayLearner] = None,
        shadow_calibrator: Optional[ShadowCalibrator] = None,
        enable_cut_analysis: bool = True,
        enable_compound_plans: bool = True,
    ) -> None:
        self.ingestor = ingestor or TelemetryIngestor()
        self.propagator = propagator or HybridPropagator()
        self.deadline_calc = deadline_calc or DeadlineCalculator()
        self.cut_gen = cut_gen or TimeExpandedCutGenerator()
        self.evaluator = evaluator or CounterfactualEvaluator(self.propagator, self.deadline_calc)
        self.delay_learner = delay_learner or DelayLearner()
        self.shadow_calibrator = shadow_calibrator or ShadowCalibrator()
        self.enable_cut_analysis = enable_cut_analysis
        self.enable_compound_plans = enable_compound_plans

    def run_decision_cycle(
        self,
        plant: PlantGraph,
        initiating_node: str,
        telemetry: Optional[List[TelemetrySample]] = None,
        reference_time: float = 0.0,
        active_config: Optional[str] = None,
        relevant_constraint_ids: Optional[List[str]] = None,
        eval_start_time_min: float = 0.0,
        seed: int = 42,
    ) -> DecisionRecommendation:
        """Execute the 9-step decision cycle from Section 9.8."""
        # Step 1: Ingest and time-align data; flag missing/stale/skewed signals
        if telemetry is not None:
            _, dq = self.ingestor.ingest(telemetry, reference_time=reference_time)
        else:
            dq = DataQualityReport(overall_confidence=1.0)

        # Combine data confidence with dependency graph edge confidence
        graph_conf = plant.get_edge_confidence_min()
        effective_conf = min(dq.overall_confidence, graph_conf)
        if graph_conf < self.ingestor.confidence_abstain_threshold:
            dq.reasons.append(f"Low dependency edge confidence ({graph_conf:.2f}); engineering verification required.")
            dq.abstain_recommended = True

        # Step 2: Update active dependency graph for current production configuration
        working_plant = plant.clone()
        if active_config is not None:
            working_plant.update_config_activation(active_config)

        # Step 3: Infer propagation paths and limit-crossing time distribution (no-action baseline)
        baseline_ens = self.propagator.simulate(
            plant=working_plant,
            initiating_node=initiating_node,
            uncertainty_multiplier=dq.uncertainty_multiplier,
            rng=np.random.default_rng(seed),
        )

        # Determine threatened downstream nodes (constraints with P(crossing) > 0)
        threatened_nodes: List[str] = []
        cids_to_check = relevant_constraint_ids or list(working_plant.constraints.keys())
        pess_crossings = []
        med_crossings = []
        for cid in cids_to_check:
            if cid in baseline_ens.crossing_times:
                arr = baseline_ens.crossing_times[cid]
                if np.any(np.isfinite(arr)):
                    threatened_nodes.append(working_plant.constraints[cid].node_or_edge_id)
                    arr_safe = np.where(np.isfinite(arr), arr, 1e9)
                    qp = float(np.quantile(arr_safe, self.deadline_calc.default_eps))
                    qm = float(np.quantile(arr_safe, 0.50))
                    pess_crossings.append(float("inf") if qp >= 1e8 else qp)
                    med_crossings.append(float("inf") if qm >= 1e8 else qm)

        t_cross_pess = min(pess_crossings) if pess_crossings else float("inf")
        t_cross_med = min(med_crossings) if med_crossings else float("inf")

        # Check abstention on low confidence (Table 9)
        if dq.abstain_recommended:
            return DecisionRecommendation(
                plant_id=working_plant.plant_id,
                initiating_node=initiating_node,
                advisory_only=True,
                abstained=True,
                escalation_message=(
                    "ABSTAINED: Confidence below safety threshold. "
                    "Requesting operator review or pre-approved safe-state procedure. "
                    f"Reasons: {'; '.join(dq.reasons)}"
                ),
                data_quality=dq,
                propagation_path=baseline_ens.propagation_path,
                t_cross_median_min=t_cross_med,
                t_cross_pessimistic_min=t_cross_pess,
                cut_elements=[],
                ranked_admissible=[],
                rejected_candidates=[],
                compound_plans=[],
                conformal_offset_min=0.0,
            )

        # Step 4: Generate candidates from catalogue + time-expanded cut analysis
        candidates, cut_elements = self.cut_gen.generate_candidates(
            plant=working_plant,
            initiating_node=initiating_node,
            threatened_nodes=threatened_nodes,
            use_cut_analysis=self.enable_cut_analysis,
        )

        conformal_offset = self.shadow_calibrator.conformal_offset(self.deadline_calc.default_eps)

        # Steps 5, 6, 7: Chance-constrained deadlines, graph-mutating counterfactuals,
        # hard-constraint gate, and recoverability check
        admissible: List[CandidateEvaluation] = []
        rejected: List[CandidateEvaluation] = []

        for idx, cand in enumerate(candidates):
            ev = self.evaluator.evaluate_candidate(
                plant=working_plant,
                action=cand,
                baseline_ensemble=baseline_ens,
                initiating_node=initiating_node,
                relevant_constraint_ids=relevant_constraint_ids,
                conformal_offset_min=conformal_offset,
                data_confidence=effective_conf,
                uncertainty_multiplier=dq.uncertainty_multiplier,
                eval_start_time_min=eval_start_time_min,
                seed=seed + 100 + idx * 17,
            )
            if ev.admissible:
                admissible.append(ev)
            else:
                rejected.append(ev)

        # Compound plans with coupled windows (Section 9.3)
        plan_evals: List[CompoundPlanEvaluation] = []
        if self.enable_compound_plans:
            plans = self.cut_gen.build_compound_plans(candidates)
            for pidx, pl in enumerate(plans):
                pe = self.evaluator.evaluate_compound_plan(
                    plant=working_plant,
                    plan=pl,
                    baseline_ensemble=baseline_ens,
                    initiating_node=initiating_node,
                    relevant_constraint_ids=relevant_constraint_ids,
                    seed=seed + 500 + pidx * 13,
                )
                plan_evals.append(pe)

        # Step 8: Lexicographic safety-first ranking (hard safety NEVER traded for throughput/cost)
        # All actions in `admissible` have already passed the hard-constraint feasibility gate
        # and the recoverability gate; rank by throughput preservation, operational cost, and fallback margin.
        admissible.sort(
            key=lambda e: (
                e.throughput_loss_rate,
                e.operational_cost,
                -e.min_fallback_margin_min,
            )
        )

        escalation = None
        if not admissible:
            escalation = (
                "NO ADMISSIBLE RECOVERY ACTION: All candidates failed deadline, hard constraints, "
                "or recoverability. Escalating to pre-approved plant safe-state procedure."
            )

        return DecisionRecommendation(
            plant_id=working_plant.plant_id,
            initiating_node=initiating_node,
            advisory_only=True,
            abstained=False,
            escalation_message=escalation,
            data_quality=dq,
            propagation_path=baseline_ens.propagation_path,
            t_cross_median_min=t_cross_med,
            t_cross_pessimistic_min=t_cross_pess,
            cut_elements=cut_elements,
            ranked_admissible=admissible,
            rejected_candidates=rejected,
            compound_plans=plan_evals,
            conformal_offset_min=conformal_offset,
        )
