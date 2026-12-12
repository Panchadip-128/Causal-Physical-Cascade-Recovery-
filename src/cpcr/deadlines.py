"""
Layer D: Probabilistic (Chance-Constrained) Action-Specific Intervention Window Calculator.
Implements Section 9.1:
  latest_start(a; eps) = max { t : P(t + D(a) + m(a) <= T_cross) >= 1 - eps }
  Equivalently: latest_start(a; eps) = Quantile_{eps}( T_cross - D(a) - m(a) ) - conformal_offset
Supports Open / Urgent / Expired-or-Indeterminate classification.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional
import numpy as np

from .schema import ActionRecord, PlantGraph
from .propagator import TrajectoryEnsemble


class WindowStatus(str, Enum):
    OPEN = "Open"
    URGENT = "Urgent"
    EXPIRED_OR_INDETERMINATE = "Indeterminate_or_Expired"


@dataclass
class InterventionWindow:
    action_id: str
    latest_start_min: float
    confidence_level: float       # 1 - eps
    risk_tolerance_eps: float
    t_cross_pessimistic_min: float
    t_cross_median_min: float
    nominal_effective_delay_min: float
    safety_margin_min: float
    binding_constraint_id: str
    status: WindowStatus
    conformal_offset_min: float = 0.0


class DeadlineCalculator:
    """Computes chance-constrained latest feasible start times for candidate actions."""

    def __init__(
        self,
        urgent_threshold_min: float = 2.0,
        default_eps: float = 0.05,
        seed: int = 123,
    ) -> None:
        self.urgent_threshold_min = urgent_threshold_min
        self.default_eps = default_eps
        self.seed = seed

    def compute_window(
        self,
        action: ActionRecord,
        ensemble: TrajectoryEnsemble,
        relevant_constraint_ids: Optional[List[str]] = None,
        eps: Optional[float] = None,
        conformal_offset_min: float = 0.0,
        data_confidence: float = 1.0,
        confidence_threshold: float = 0.65,
        rng: Optional[np.random.Generator] = None,
    ) -> InterventionWindow:
        """
        Compute chance-constrained latest start time using the earliest relevant
        downstream limit crossing across the trajectory ensemble.
        """
        if rng is None:
            rng = np.random.default_rng(self.seed)

        risk_eps = self.default_eps if eps is None else eps

        # Identify relevant constraints that actually cross in at least some trajectories
        cids = relevant_constraint_ids or list(ensemble.crossing_times.keys())
        valid_cids = [cid for cid in cids if cid in ensemble.crossing_times]

        if not valid_cids:
            return InterventionWindow(
                action_id=action.action_id,
                latest_start_min=float("inf"),
                confidence_level=1.0 - risk_eps,
                risk_tolerance_eps=risk_eps,
                t_cross_pessimistic_min=float("inf"),
                t_cross_median_min=float("inf"),
                nominal_effective_delay_min=action.nominal_effective_delay(),
                safety_margin_min=action.safety_margin,
                binding_constraint_id="none",
                status=WindowStatus.OPEN,
                conformal_offset_min=conformal_offset_min,
            )

        # Element-wise earliest crossing time across all relevant constraints
        stacked = np.vstack([ensemble.crossing_times[cid] for cid in valid_cids])
        earliest_t_cross = np.min(stacked, axis=0)
        # Identify binding constraint (the one with smallest pessimistic crossing)
        pess_per_c = [
            float(np.quantile(np.where(np.isfinite(ensemble.crossing_times[cid]), ensemble.crossing_times[cid], 1e9), risk_eps))
            for cid in valid_cids
        ]
        binding_cid = valid_cids[int(np.argmin(pess_per_c))]

        N = earliest_t_cross.shape[0]
        delay_samples = action.total_delay_samples(rng, N)

        # Slack S = T_cross - D(a) - m(a)
        # P(t + D(a) + m(a) <= T_cross) >= 1 - eps  <=>  P(t <= S) >= 1 - eps  <=>  t <= Quantile_eps(S)
        slack = earliest_t_cross - delay_samples - action.safety_margin - conformal_offset_min

        finite_mask = np.isfinite(earliest_t_cross)
        if not np.any(finite_mask):
            latest_start = float("inf")
            t_cross_pess = float("inf")
            t_cross_med = float("inf")
        else:
            # Use large finite sentinel to avoid inf - inf RuntimeWarning inside np.quantile
            SENTINEL = 1e9
            slack_safe = np.where(np.isfinite(slack), slack, SENTINEL)
            tc_safe = np.where(np.isfinite(earliest_t_cross), earliest_t_cross, SENTINEL)
            q_ls = float(np.quantile(slack_safe, risk_eps))
            q_pess = float(np.quantile(tc_safe, risk_eps))
            q_med = float(np.quantile(tc_safe, 0.50))
            latest_start = float("inf") if q_ls >= 1e8 else q_ls
            t_cross_pess = float("inf") if q_pess >= 1e8 else q_pess
            t_cross_med = float("inf") if q_med >= 1e8 else q_med

        # Determine window status
        if data_confidence < confidence_threshold or np.isnan(latest_start) or latest_start < -1e-6:
            status = WindowStatus.EXPIRED_OR_INDETERMINATE
        elif latest_start <= self.urgent_threshold_min:
            status = WindowStatus.URGENT
        else:
            status = WindowStatus.OPEN

        return InterventionWindow(
            action_id=action.action_id,
            latest_start_min=latest_start,
            confidence_level=1.0 - risk_eps,
            risk_tolerance_eps=risk_eps,
            t_cross_pessimistic_min=t_cross_pess,
            t_cross_median_min=t_cross_med,
            nominal_effective_delay_min=action.nominal_effective_delay(),
            safety_margin_min=action.safety_margin,
            binding_constraint_id=binding_cid,
            status=status,
            conformal_offset_min=conformal_offset_min,
        )
