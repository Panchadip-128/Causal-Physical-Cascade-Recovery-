"""
Layer B: Formal Typed Time-Dependent Dependency Graph Data Structures.
Implements Table 3 of the Invention Disclosure:
  - MachineNode, BufferNode, UtilityNode, ControlNode
  - DependencyEdge (material, utility, electrical, control, sequence, load_transfer)
  - DelayDist (probabilistic delay distribution)
  - ActionRecord (graph-mutating and setpoint-modifying actions + fallback links)
  - ConstraintRecord (hard/soft limits)
  - PlantGraph (time-dependent, mutable dependency network)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class EdgeType(str, Enum):
    MATERIAL = "material"
    UTILITY = "utility"
    ELECTRICAL = "electrical"
    CONTROL = "control"
    SEQUENCE = "sequence"
    LOAD_TRANSFER = "load_transfer"


class Provenance(str, Enum):
    ENGINEERING_CONFIGURED = "engineering_configured"
    OPERATOR_VERIFIED = "operator_verified"
    DATA_INFERRED = "data_inferred"


class ConstraintSeverity(str, Enum):
    HARD = "hard"
    SOFT = "soft"


class ActionType(str, Enum):
    SLOWDOWN = "slowdown"
    CONTROLLED_HOLD = "controlled_hold"
    ALTERNATE_ROUTE = "alternate_route"
    ISOLATION = "isolation"
    BUFFER_ADJUSTMENT = "buffer_adjustment"
    LOAD_REDISTRIBUTION = "load_redistribution"
    MAINTENANCE_DISPATCH = "maintenance_dispatch"
    SAFE_STATE = "safe_state"


@dataclass
class DelayDist:
    """Probabilistic delay distribution (minutes). Truncated normal >= 0."""
    mean: float
    std: float = 0.0
    min_val: float = 0.0

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        if self.std <= 0.0:
            return np.full(size, max(self.min_val, self.mean), dtype=float)
        raw = rng.normal(self.mean, self.std, size=size)
        return np.maximum(self.min_val, raw)

    def quantile(self, q: float) -> float:
        if self.std <= 0.0:
            return max(self.min_val, self.mean)
        from scipy.stats import norm
        return max(self.min_val, float(self.mean + norm.ppf(q) * self.std))


@dataclass
class MachineNode:
    node_id: str
    name: str
    operating_state: str = "running"  # running, degraded, held, faulted
    nominal_capacity: float = 10.0    # units/min
    current_rate: float = 10.0        # units/min
    rate_std: float = 0.0             # estimation uncertainty (units/min)
    hard_rate_limit: float = 10.0     # max rated units/min
    min_operating_rate: float = 0.0
    health_index: float = 1.0         # [0, 1]
    utility_draw_per_unit: float = 0.0  # % utility per unit/min
    approved_actions: List[str] = field(default_factory=list)


@dataclass
class BufferNode:
    node_id: str
    name: str
    occupancy: float = 0.0
    max_capacity: float = 40.0
    min_safe_level: float = 0.0
    inflow_rate: float = 0.0
    outflow_rate: float = 0.0


@dataclass
class UtilityNode:
    node_id: str
    name: str
    supply_capacity: float = 100.0     # % or kW / Nm3/h
    base_utilisation: float = 0.0      # baseline utilisation from unmodeled consumers
    current_utilisation: float = 70.0
    hard_limit: float = 90.0
    soft_limit: float = 85.0
    consuming_nodes: List[str] = field(default_factory=list)


@dataclass
class ControlNode:
    node_id: str
    name: str
    interlocks: List[str] = field(default_factory=list)
    authority_level: str = "advisory"  # advisory only in initial embodiment


@dataclass
class DependencyEdge:
    edge_id: str
    source: str
    target: str
    edge_type: EdgeType
    capacity: float = 12.0
    delay: DelayDist = field(default_factory=lambda: DelayDist(0.5, 0.05))
    active: bool = True
    activation_condition: str = "default_production_mode"
    provenance: Provenance = Provenance.ENGINEERING_CONFIGURED
    confidence: float = 1.0
    last_verified: str = "2026-12-12"
    flow_share: float = 1.0  # fraction or absolute diverted flow metadata


@dataclass
class ConstraintRecord:
    constraint_id: str
    node_or_edge_id: str
    metric: str                 # occupancy_max, occupancy_min, rate_max, util_max, edge_flow_max
    limit_value: float
    severity: ConstraintSeverity = ConstraintSeverity.HARD
    source: str = "equipment_rating"
    risk_tolerance_eps: float = 0.05


@dataclass
class AdverseScenarioSpec:
    """Defines a credible under-performance / delayed-stabilisation outcome."""
    scenario_id: str
    description: str
    effectiveness_factor: float = 1.0      # e.g., 0.5 = achieves only half nominal reduction
    extra_response_delay: float = 0.0      # e.g., +3.0 min stabilisation delay
    detection_lag_after_nominal: float = 1.0  # min after nominal effective time to detect shortfall
    use_no_action_fallback_ref: bool = False  # True when delayed action has not yet taken effect


@dataclass
class ActionRecord:
    action_id: str
    name: str
    action_type: ActionType
    target_nodes: List[str]
    decision_delay: DelayDist
    actuation_delay: DelayDist
    response_delay: DelayDist
    safety_margin: float = 2.0
    approved: bool = True
    # Parameter payload for counterfactual mutation
    params: Dict[str, Any] = field(default_factory=dict)
    # Edges to activate or deactivate (graph-mutating actions)
    activate_edges: List[str] = field(default_factory=list)
    deactivate_edges: List[str] = field(default_factory=list)
    # Linked plant-approved fallback action IDs
    fallback_action_ids: List[str] = field(default_factory=list)
    # Adverse scenarios for recoverability check
    adverse_scenarios: List[AdverseScenarioSpec] = field(default_factory=list)
    # Optional duration limit (e.g., controlled hold <= 2.0 min)
    max_duration: Optional[float] = None
    # Soft-objective cost proxies (throughput loss units/min, operational cost)
    throughput_loss_rate: float = 0.0
    operational_cost: float = 0.0
    # Shared resource tag for coupled-window modeling (e.g., "operator_1", "gate_C2")
    shared_resource: Optional[str] = None
    # Whether derived by time-expanded cut analysis
    structure_derived: bool = False

    def total_delay_samples(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return (
            self.decision_delay.sample(rng, n)
            + self.actuation_delay.sample(rng, n)
            + self.response_delay.sample(rng, n)
        )

    def nominal_effective_delay(self) -> float:
        return self.decision_delay.mean + self.actuation_delay.mean + self.response_delay.mean

    def nominal_total_allowance(self) -> float:
        return self.nominal_effective_delay() + self.safety_margin


@dataclass
class PlantGraph:
    """Typed, time-dependent industrial dependency network."""
    plant_id: str
    production_config: str = "standard_line"
    machines: Dict[str, MachineNode] = field(default_factory=dict)
    buffers: Dict[str, BufferNode] = field(default_factory=dict)
    utilities: Dict[str, UtilityNode] = field(default_factory=dict)
    controls: Dict[str, ControlNode] = field(default_factory=dict)
    edges: Dict[str, DependencyEdge] = field(default_factory=dict)
    constraints: Dict[str, ConstraintRecord] = field(default_factory=dict)
    actions: Dict[str, ActionRecord] = field(default_factory=dict)

    def clone(self) -> "PlantGraph":
        return copy.deepcopy(self)

    def active_edges(self, edge_type: Optional[EdgeType] = None) -> List[DependencyEdge]:
        res = [e for e in self.edges.values() if e.active]
        if edge_type is not None:
            res = [e for e in res if e.edge_type == edge_type]
        return res

    def all_node_ids(self) -> List[str]:
        return (
            list(self.machines.keys())
            + list(self.buffers.keys())
            + list(self.utilities.keys())
            + list(self.controls.keys())
        )

    def get_edge_confidence_min(self) -> float:
        active = self.active_edges()
        if not active:
            return 1.0
        return min(e.confidence for e in active)

    def update_config_activation(self, active_config: str) -> None:
        """Update time-dependent edge activation for the active production configuration."""
        self.production_config = active_config
        for e in self.edges.values():
            if e.activation_condition == "default_production_mode":
                e.active = True
            elif e.activation_condition.startswith("config:"):
                req = e.activation_condition.split(":", 1)[1]
                e.active = (req == active_config)
            # Action-triggered edges remain inactive until mutated by an action
