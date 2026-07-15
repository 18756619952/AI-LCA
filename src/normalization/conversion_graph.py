"""Generic conversion graph utilities for mixed-basis LCI normalization.

This module is intentionally product-agnostic. It represents relations like:
    0.562 MJ final product / MJ intermediate
as an edge:
    from_node = "MJ intermediate"
    to_node   = "MJ final product"
    factor    = 0.562   # to_node per from_node

If the target functional unit is "1 MJ final product", the graph can infer:
    MJ intermediate per FU = 1 / 0.562
and then use other edges to infer, for example:
    kg feedstock per FU = 0.13 * MJ intermediate per FU
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class ConversionEdge:
    from_node: str
    to_node: str
    factor: float
    source_record_id: Optional[str] = None
    source_flow_name: Optional[str] = None
    source_unit: Optional[str] = None
    role: Optional[str] = None
    confidence: str = "medium"
    source: str = "rule_or_llm"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConversionPath:
    target_node: str
    requested_node: str
    factor_per_functional_unit: float
    path_edges: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_node": self.target_node,
            "requested_node": self.requested_node,
            "factor_per_functional_unit": self.factor_per_functional_unit,
            "path_edges": self.path_edges,
        }


class ConversionGraph:
    """Bidirectional multiplicative graph for basis conversion."""

    def __init__(self, target_node: str, target_amount_per_fu: float = 1.0) -> None:
        self.target_node = canonical_node(target_node)
        self.target_amount_per_fu = float(target_amount_per_fu)
        self._adj: Dict[str, List[Tuple[str, float, ConversionEdge, bool]]] = {}
        self._edges: List[ConversionEdge] = []

    def add_edge(self, edge: ConversionEdge) -> None:
        if edge.factor is None or edge.factor == 0:
            raise ValueError(f"Invalid conversion factor for edge {edge}")
        from_node = canonical_node(edge.from_node)
        to_node = canonical_node(edge.to_node)
        normalized = ConversionEdge(
            from_node=from_node,
            to_node=to_node,
            factor=float(edge.factor),
            source_record_id=edge.source_record_id,
            source_flow_name=edge.source_flow_name,
            source_unit=edge.source_unit,
            role=edge.role,
            confidence=edge.confidence,
            source=edge.source,
        )
        self._edges.append(normalized)
        self._adj.setdefault(from_node, []).append((to_node, normalized.factor, normalized, False))
        self._adj.setdefault(to_node, []).append((from_node, 1.0 / normalized.factor, normalized, True))

    def add_edges(self, edges: Iterable[ConversionEdge]) -> None:
        for edge in edges:
            self.add_edge(edge)

    @property
    def edges(self) -> List[ConversionEdge]:
        return list(self._edges)

    def factor_per_fu(self, requested_node: str) -> Optional[ConversionPath]:
        """Return amount of requested_node per target functional unit.

        If target FU is 1 unit final product, and requested_node is a feedstock
        mass node, returns that mass node per FU.
        """
        requested = canonical_node(requested_node)
        if nodes_equivalent(requested, self.target_node):
            return ConversionPath(
                target_node=self.target_node,
                requested_node=requested,
                factor_per_functional_unit=self.target_amount_per_fu,
                path_edges=[],
            )

        q = deque([(self.target_node, self.target_amount_per_fu, [])])
        visited = {self.target_node}
        while q:
            node, factor, path = q.popleft()
            for nxt, edge_factor, edge, reversed_edge in self._adj.get(node, []):
                if nxt in visited:
                    continue
                next_factor = factor * edge_factor
                path_item = {
                    "from_node": node,
                    "to_node": nxt,
                    "edge_from_node": edge.from_node,
                    "edge_to_node": edge.to_node,
                    "edge_factor_to_per_from": edge.factor,
                    "used_reversed": reversed_edge,
                    "step_factor": edge_factor,
                    "source_record_id": edge.source_record_id,
                    "source_flow_name": edge.source_flow_name,
                    "role": edge.role,
                    "source": edge.source,
                }
                next_path = path + [path_item]
                if nodes_equivalent(nxt, requested):
                    return ConversionPath(
                        target_node=self.target_node,
                        requested_node=requested,
                        factor_per_functional_unit=next_factor,
                        path_edges=next_path,
                    )
                visited.add(nxt)
                q.append((nxt, next_factor, next_path))
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_node": self.target_node,
            "target_amount_per_fu": self.target_amount_per_fu,
            "edges": [edge.to_dict() for edge in self._edges],
        }


def canonical_node(node: str) -> str:
    if node is None:
        return ""
    text = str(node).strip()
    text = " ".join(text.replace("_", " ").split())
    # Preserve unit case but normalize common variants.
    replacements = {
        "mj ": "MJ ",
        "kwh ": "kWh ",
        "kg ": "kg ",
        "g ": "g ",
    }
    low = text.lower()
    for src, dst in replacements.items():
        if low.startswith(src):
            return dst + text[len(src):].strip()
    return text


def nodes_equivalent(a: str, b: str) -> bool:
    return canonical_node(a).lower() == canonical_node(b).lower()
