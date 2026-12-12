"""
Layer C: Hybrid Causal-Physical Propagation Estimator.
Simulates material conservation, buffer accumulation/drainage, conveyor lag,
shared utility utilisation, and machine capacity constraints over an ensemble
of stochastic trajectories to produce:
  - State trajectories with uncertainty bands
  - Predicted propagation path from initiating asset
  - Probability distribution of limit-crossing time T_cross for each hard constraint
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import networkx as nx

from .schema import (
    ConstraintRecord,
    ConstraintSeverity,
    EdgeType,
    PlantGraph,
)


@dataclass
class TrajectoryEnsemble:
    """Monte Carlo trajectory ensemble over horizon [0, H] with step dt."""
    times: np.ndarray                                # shape (T,)
    buffer_occupancy: Dict[str, np.ndarray]          # node_id -> shape (N, T)
    machine_rate: Dict[str, np.ndarray]              # node_id -> shape (N, T)
    utility_util: Dict[str, np.ndarray]              # node_id -> shape (N, T)
    edge_flow: Dict[str, np.ndarray]                 # edge_id -> shape (N, T)
    crossing_times: Dict[str, np.ndarray]            # constraint_id -> shape (N,) (np.inf if never crossed)
    hard_violation_prob: Dict[str, float]            # constraint_id -> P(violation in [0, H])
    any_hard_violation_prob: float
    propagation_path: List[str] = field(default_factory=list)


class HybridPropagator:
    """
    Hybrid causal + physics-informed propagator.
    Uses discrete-time conservation equations over active dependency edges,
    preserving exact analytical flow/buffer/utility balances while propagating
    parameter and delay uncertainties across N Monte Carlo rollouts.
    """

    def __init__(
        self,
        horizon_min: float = 30.0,
        dt_min: float = 0.1,
        n_samples: int = 1000,
        ignore_conveyor_lag: bool = False,
        seed: int = 42,
    ) -> None:
        self.horizon_min = horizon_min
        self.dt_min = dt_min
        self.n_samples = n_samples
        self.ignore_conveyor_lag = ignore_conveyor_lag
        self.seed = seed

    def trace_propagation_path(self, plant: PlantGraph, initiating_node: str) -> List[str]:
        """Trace causal propagation path from the initiating abnormal node across active edges."""
        G = nx.DiGraph()
        for e in plant.active_edges():
            # Include both forward material/utility/control flow and reverse backpressure (buffer blocking)
            G.add_edge(e.source, e.target, edge_type=e.edge_type.value)
            if e.edge_type == EdgeType.MATERIAL:
                # Downstream slowdown causes upstream buffer accumulation (backpressure)
                G.add_edge(e.target, e.source, edge_type="backpressure")

        if initiating_node not in G:
            return [initiating_node]

        visited = [initiating_node]
        queue = [initiating_node]
        seen = {initiating_node}
        while queue:
            curr = queue.pop(0)
            for nxt in G.successors(curr):
                if nxt not in seen:
                    seen.add(nxt)
                    visited.append(nxt)
                    queue.append(nxt)
        return visited

    def simulate(
        self,
        plant: PlantGraph,
        initiating_node: Optional[str] = None,
        action_schedule: Optional[List[Dict]] = None,
        uncertainty_multiplier: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> TrajectoryEnsemble:
        """
        Simulate the plant over [0, horizon_min].
        action_schedule: optional list of scheduled state/edge mutations:
          {
            "effective_times": np.ndarray of shape (N,),  # per-sample time when action takes effect
            "end_times": Optional[np.ndarray of shape (N,)], # optional end time (e.g., controlled hold)
            "post_end_rate": Optional[Dict[str, float]],  # staged restart rate after hold
            "machine_rate_deltas": Dict[str, float],      # delta applied to machine rate
            "machine_rate_targets": Dict[str, float],     # absolute target rate
            "divert_edge_id": Optional[str],              # alternate route edge activated
            "divert_flow": float,                         # flow diverted from primary to alternate
            "divert_from_buffer": Optional[str],          # buffer relieved by diversion
            "divert_to_machine": Optional[str],           # machine receiving diverted flow
            "utility_delta": Dict[str, float],            # extra utility draw delta
          }
        """
        if rng is None:
            rng = np.random.default_rng(self.seed)

        n_steps = int(round(self.horizon_min / self.dt_min)) + 1
        times = np.linspace(0.0, self.horizon_min, n_steps)
        N = self.n_samples

        # Sample baseline machine rates (accounting for estimation uncertainty)
        base_rates: Dict[str, np.ndarray] = {}
        for mid, m in plant.machines.items():
            eff_std = m.rate_std * uncertainty_multiplier
            if eff_std > 0:
                samples = rng.normal(m.current_rate, eff_std, size=N)
                samples = np.clip(samples, m.min_operating_rate, m.hard_rate_limit * 1.5)
            else:
                samples = np.full(N, m.current_rate, dtype=float)
            base_rates[mid] = samples

        # Allocate trajectory arrays
        machine_rate = {mid: np.zeros((N, n_steps), dtype=float) for mid in plant.machines}
        buffer_occ = {bid: np.zeros((N, n_steps), dtype=float) for bid in plant.buffers}
        utility_util = {uid: np.zeros((N, n_steps), dtype=float) for uid in plant.utilities}
        edge_flow = {eid: np.zeros((N, n_steps), dtype=float) for eid in plant.edges}

        # Initial buffer occupancies
        for bid, b in plant.buffers.items():
            buffer_occ[bid][:, 0] = b.occupancy

        # Build topology lookup for material edges
        mat_edges = [e for e in plant.edges.values() if e.edge_type == EdgeType.MATERIAL]
        active_mat_in_to_buf: Dict[str, List[str]] = {bid: [] for bid in plant.buffers}
        active_mat_out_of_buf: Dict[str, List[str]] = {bid: [] for bid in plant.buffers}

        for e in mat_edges:
            if e.active:
                if e.target in plant.buffers:
                    active_mat_in_to_buf[e.target].append(e.edge_id)
                if e.source in plant.buffers:
                    active_mat_out_of_buf[e.source].append(e.edge_id)

        # Conveyor lag steps per edge
        edge_lag_steps: Dict[str, int] = {}
        for eid, e in plant.edges.items():
            if self.ignore_conveyor_lag:
                edge_lag_steps[eid] = 0
            else:
                edge_lag_steps[eid] = max(0, int(round(e.delay.mean / self.dt_min)))

        # Time-stepping simulation (vectorized across N samples)
        for k in range(n_steps):
            t = times[k]

            # 1. Compute instantaneous machine rates after any active scheduled actions
            cur_rates: Dict[str, np.ndarray] = {mid: base_rates[mid].copy() for mid in plant.machines}
            extra_divert_by_edge: Dict[str, np.ndarray] = {}
            extra_divert_relief_buf: Dict[str, np.ndarray] = {}
            extra_load_machine: Dict[str, np.ndarray] = {}
            extra_util: Dict[str, np.ndarray] = {uid: np.zeros(N, dtype=float) for uid in plant.utilities}

            if action_schedule:
                for act in action_schedule:
                    eff_t = act["effective_times"]  # shape (N,)
                    end_t = act.get("end_times", None)
                    active_mask = t >= eff_t
                    if end_t is not None:
                        post_end_mask = t >= end_t
                        active_mask = active_mask & (~post_end_mask)
                    else:
                        post_end_mask = np.zeros(N, dtype=bool)

                    # Apply target rates
                    for mid, target_r in act.get("machine_rate_targets", {}).items():
                        if mid in cur_rates:
                            cur_rates[mid] = np.where(active_mask, target_r, cur_rates[mid])
                    # Apply rate deltas
                    for mid, delta_r in act.get("machine_rate_deltas", {}).items():
                        if mid in cur_rates:
                            cur_rates[mid] = np.where(active_mask, np.maximum(0.0, cur_rates[mid] + delta_r), cur_rates[mid])
                    # Apply post-end staged restart rates (supports fixed float or "match:<node_id>")
                    if end_t is not None and act.get("post_end_rate"):
                        for mid, restart_spec in act["post_end_rate"].items():
                            if mid in cur_rates:
                                if isinstance(restart_spec, str) and restart_spec.startswith("match:"):
                                    ref_mid = restart_spec.split(":", 1)[1]
                                    restart_vec = base_rates.get(ref_mid, cur_rates[mid])
                                else:
                                    restart_vec = float(restart_spec)
                                cur_rates[mid] = np.where(post_end_mask, restart_vec, cur_rates[mid])

                    # Apply graph-mutating alternate route diversion
                    div_eid = act.get("divert_edge_id")
                    div_flow = float(act.get("divert_flow", 0.0))
                    if div_eid and div_flow > 0.0:
                        div_vec = np.where(active_mask, div_flow, 0.0)
                        extra_divert_by_edge[div_eid] = extra_divert_by_edge.get(div_eid, np.zeros(N)) + div_vec
                        rel_buf = act.get("divert_from_buffer")
                        if rel_buf:
                            extra_divert_relief_buf[rel_buf] = extra_divert_relief_buf.get(rel_buf, np.zeros(N)) + div_vec
                        to_m = act.get("divert_to_machine")
                        if to_m:
                            extra_load_machine[to_m] = extra_load_machine.get(to_m, np.zeros(N)) + div_vec

                    # Extra utility delta
                    for uid, du in act.get("utility_delta", {}).items():
                        if uid in extra_util:
                            extra_util[uid] += np.where(active_mask, du, 0.0)

            # Add transferred load onto receiving machines
            for mid, add_load in extra_load_machine.items():
                if mid in cur_rates:
                    cur_rates[mid] = cur_rates[mid] + add_load

            for mid in plant.machines:
                machine_rate[mid][:, k] = cur_rates[mid]

            # 2. Compute material edge flows
            for eid, e in plant.edges.items():
                if e.edge_type != EdgeType.MATERIAL:
                    continue
                if eid in extra_divert_by_edge:
                    edge_flow[eid][:, k] = extra_divert_by_edge[eid]
                elif e.active:
                    if e.source in plant.machines:
                        src_flow = cur_rates[e.source] * e.flow_share
                        # Subtract any flow diverted away from this primary edge if target is relieved buffer
                        if e.target in extra_divert_relief_buf:
                            src_flow = np.maximum(0.0, src_flow - extra_divert_relief_buf[e.target])
                        edge_flow[eid][:, k] = src_flow
                    elif e.source in plant.buffers and e.target in plant.machines:
                        edge_flow[eid][:, k] = cur_rates[e.target]

            # 3. Compute utility utilisation
            for uid, u in plant.utilities.items():
                # Compute delta from baseline machine rates
                util_val = np.full(N, u.current_utilisation, dtype=float)
                for mid in u.consuming_nodes:
                    if mid in plant.machines:
                        m = plant.machines[mid]
                        if m.utility_draw_per_unit > 0.0:
                            util_val = util_val + (cur_rates[mid] - m.current_rate) * m.utility_draw_per_unit
                util_val = util_val + extra_util[uid]
                utility_util[uid][:, k] = np.maximum(0.0, util_val)

            # 4. Update buffer occupancies for next step k+1
            if k < n_steps - 1:
                for bid, b in plant.buffers.items():
                    inflow = np.zeros(N, dtype=float)
                    for eid in active_mat_in_to_buf[bid]:
                        lag = edge_lag_steps[eid]
                        src_k = max(0, k - lag)
                        inflow += edge_flow[eid][:, src_k]

                    outflow = np.zeros(N, dtype=float)
                    for eid in active_mat_out_of_buf[bid]:
                        outflow += edge_flow[eid][:, k]

                    next_occ = buffer_occ[bid][:, k] + (inflow - outflow) * self.dt_min
                    buffer_occ[bid][:, k + 1] = next_occ

        # 5. Evaluate all constraints and crossing times
        crossing_times: Dict[str, np.ndarray] = {}
        hard_viol_prob: Dict[str, float] = {}
        any_hard_viol = np.zeros(N, dtype=bool)

        for cid, c in plant.constraints.items():
            series = self._extract_metric_series(c, buffer_occ, machine_rate, utility_util, edge_flow)
            if series is None:
                continue

            if c.metric in ("occupancy_max", "rate_max", "util_max", "edge_flow_max"):
                viol_mask = series > (c.limit_value + 1e-9)
                # For crossing time of buffer overflow, also detect exact >= limit
                if c.metric == "occupancy_max":
                    viol_mask = series >= (c.limit_value - 1e-9)
            elif c.metric == "occupancy_min":
                viol_mask = series <= (c.limit_value + 1e-9)
            else:
                viol_mask = series > (c.limit_value + 1e-9)

            has_viol = np.any(viol_mask, axis=1)
            first_idx = np.argmax(viol_mask, axis=1)
            t_cross = np.where(has_viol, times[first_idx], np.inf)
            crossing_times[cid] = t_cross

            if c.severity == ConstraintSeverity.HARD:
                hard_viol_prob[cid] = float(np.mean(has_viol))
                any_hard_viol = any_hard_viol | has_viol

        prop_path = self.trace_propagation_path(plant, initiating_node) if initiating_node else []

        return TrajectoryEnsemble(
            times=times,
            buffer_occupancy=buffer_occ,
            machine_rate=machine_rate,
            utility_util=utility_util,
            edge_flow=edge_flow,
            crossing_times=crossing_times,
            hard_violation_prob=hard_viol_prob,
            any_hard_violation_prob=float(np.mean(any_hard_viol)),
            propagation_path=prop_path,
        )

    @staticmethod
    def _extract_metric_series(
        c: ConstraintRecord,
        buffer_occ: Dict[str, np.ndarray],
        machine_rate: Dict[str, np.ndarray],
        utility_util: Dict[str, np.ndarray],
        edge_flow: Dict[str, np.ndarray],
    ) -> Optional[np.ndarray]:
        target = c.node_or_edge_id
        if c.metric in ("occupancy_max", "occupancy_min") and target in buffer_occ:
            return buffer_occ[target]
        if c.metric == "rate_max" and target in machine_rate:
            return machine_rate[target]
        if c.metric == "util_max" and target in utility_util:
            return utility_util[target]
        if c.metric == "edge_flow_max" and target in edge_flow:
            return edge_flow[target]
        return None
