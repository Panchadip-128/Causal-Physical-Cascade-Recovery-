"""
Layer E: Candidate Action Generator with Time-Expanded Minimum-Cost Cut Analysis (Section 9.5)
and Ordered Compound Plan Builder (Section 9.3).

Constructs a time-expanded graph G_T replicating plant nodes across discrete time layers
weighted by transfer delay and capacity, computes a minimum-cost s-t cut separating the
initiating fault asset from downstream assets whose limits would be crossed, and maps cut
elements to plant-approved actions tagged as structure_derived=True.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import networkx as nx

from .schema import ActionRecord, EdgeType, PlantGraph


@dataclass
class CutElement:
    source_node: str
    target_node: str
    time_step: int
    edge_id: str
    cut_cost: float


@dataclass
class CompoundPlan:
    plan_id: str
    action_ids: List[str]
    description: str


class TimeExpandedCutGenerator:
    """Derives cascade-breaking candidate actions via minimum-cost cut on a time-expanded graph."""

    def __init__(self, time_horizon_steps: int = 12, dt_step_min: float = 1.0) -> None:
        self.time_horizon_steps = time_horizon_steps
        self.dt_step_min = dt_step_min

    def compute_time_expanded_cut(
        self,
        plant: PlantGraph,
        initiating_node: str,
        threatened_nodes: List[str],
    ) -> Tuple[float, List[CutElement]]:
        """
        Build time-expanded directed flow network G_T and compute minimum s-t cut
        separating (initiating_node, t=0) from {(v, t) : v in threatened_nodes, t <= H}.
        """
        if not threatened_nodes:
            return 0.0, []

        G = nx.DiGraph()
        SUPER_S = "__SOURCE__"
        SUPER_T = "__SINK__"
        H = self.time_horizon_steps

        # Connect super-source to initiating node at t=0
        G.add_edge(SUPER_S, (initiating_node, 0), capacity=1e6, meta=("init", initiating_node, 0))

        # Temporal persistence edges (node stays in state across time steps)
        all_nodes = plant.all_node_ids()
        for n in all_nodes:
            for t in range(H):
                G.add_edge((n, t), (n, t + 1), capacity=1e4, meta=("persist", n, t))

        # Active physical/causal dependency edges replicated across time with delay
        for e in plant.active_edges():
            lag = max(1, int(round(e.delay.mean / self.dt_step_min)))
            # Cost weighted by capacity and confidence (cutting lower-capacity/earlier edges preferred)
            cost = max(0.5, float(e.capacity))
            for t in range(H - lag + 1):
                # Forward propagation
                G.add_edge((e.source, t), (e.target, t + lag), capacity=cost, meta=(e.edge_id, e.source, e.target, t))
                # Reverse backpressure for material edges (downstream slowdown blocks upstream buffer/machine)
                if e.edge_type == EdgeType.MATERIAL:
                    G.add_edge(
                        (e.target, t),
                        (e.source, t + lag),
                        capacity=cost,
                        meta=(e.edge_id + "_backpressure", e.target, e.source, t),
                    )

        # Connect threatened nodes across all time steps to super-sink
        for v in threatened_nodes:
            if v == initiating_node:
                continue
            for t in range(1, H + 1):
                G.add_edge((v, t), SUPER_T, capacity=1e6, meta=("sink", v, t))

        if SUPER_T not in G or not nx.has_path(G, SUPER_S, SUPER_T):
            return 0.0, []

        cut_value, (reachable, non_reachable) = nx.minimum_cut(G, SUPER_S, SUPER_T)
        cut_elements: List[CutElement] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for u in reachable:
            for v in G.successors(u):
                if v in non_reachable:
                    meta = G[u][v].get("meta", ())
                    if len(meta) == 4:
                        eid, src_n, dst_n, t_idx = meta
                        if (src_n, dst_n) not in seen_pairs:
                            seen_pairs.add((src_n, dst_n))
                            cut_elements.append(
                                CutElement(
                                    source_node=src_n,
                                    target_node=dst_n,
                                    time_step=int(t_idx),
                                    edge_id=str(eid),
                                    cut_cost=float(G[u][v]["capacity"]),
                                )
                            )

        return float(cut_value), cut_elements

    def generate_candidates(
        self,
        plant: PlantGraph,
        initiating_node: str,
        threatened_nodes: List[str],
        use_cut_analysis: bool = True,
    ) -> Tuple[List[ActionRecord], List[CutElement]]:
        """
        Combine approved catalogue actions with structure-derived cut tags.
        Returns prioritized candidate list and the cut elements discovered.
        """
        cut_elements: List[CutElement] = []
        cut_nodes: Set[str] = set()

        if use_cut_analysis and threatened_nodes:
            _, cut_elements = self.compute_time_expanded_cut(plant, initiating_node, threatened_nodes)
            for ce in cut_elements:
                cut_nodes.add(ce.source_node)
                cut_nodes.add(ce.target_node)

        # Include immediate upstream actuators that feed a buffer in cut_nodes
        actuatable_cut_nodes: Set[str] = set(cut_nodes)
        for e in plant.active_edges(EdgeType.MATERIAL):
            if e.target in cut_nodes:
                actuatable_cut_nodes.add(e.source)

        candidates: List[ActionRecord] = []
        for act in plant.actions.values():
            if not act.approved:
                continue
            # Clone action record to tag structure-derived status cleanly
            import copy
            a_copy = copy.deepcopy(act)
            if use_cut_analysis and actuatable_cut_nodes:
                # Check if action touches any node in the minimum time-expanded cut
                # or feeds/relieves a buffer in the cut
                touches_cut = any(n in actuatable_cut_nodes for n in a_copy.target_nodes)
                relieves_cut = a_copy.params.get("divert_from_buffer") in cut_nodes
                if touches_cut or relieves_cut:
                    a_copy.structure_derived = True
            candidates.append(a_copy)

        # Prioritize structure-derived candidates first while retaining full approved catalogue
        candidates.sort(key=lambda a: (not a.structure_derived, a.action_id))
        return candidates, cut_elements

    @staticmethod
    def build_compound_plans(candidates: List[ActionRecord]) -> List[CompoundPlan]:
        """
        Build candidate 2-step ordered compound plans (e.g., short controlled hold -> slowdown,
        or slowdown -> staged alternate route) from approved actions.
        """
        plans: List[CompoundPlan] = []
        by_id = {a.action_id: a for a in candidates}
        ids = list(by_id.keys())

        for i, aid1 in enumerate(ids):
            for j, aid2 in enumerate(ids):
                if i == j:
                    continue
                a1, a2 = by_id[aid1], by_id[aid2]
                # Meaningful compound plans: hold followed by slowdown, or slowdown followed by route/isolation
                if a1.action_type.value == "controlled_hold" and a2.action_type.value == "slowdown":
                    plans.append(
                        CompoundPlan(
                            plan_id=f"PLAN_{aid1}_THEN_{aid2}",
                            action_ids=[aid1, aid2],
                            description=f"Immediate {a1.name} followed by staged {a2.name}",
                        )
                    )
                elif a1.action_type.value == "slowdown" and a2.action_type.value == "alternate_route":
                    plans.append(
                        CompoundPlan(
                            plan_id=f"PLAN_{aid1}_THEN_{aid2}",
                            action_ids=[aid1, aid2],
                            description=f"{a1.name} to buy time, then {a2.name}",
                        )
                    )
        return plans
