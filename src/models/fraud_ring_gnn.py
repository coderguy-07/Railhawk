"""
GNN Fraud Ring Detection — GraphSAGE (PyTorch Geometric).

Async post-decision: NOT in hot path. Runs after response returned.
Trigger: any BLOCK decision → traverse 2-hop neighborhood.
Output: fraud ring score + linked account list → update blocklists.

Graph nodes: users, devices, phone numbers, BC agents, bank accounts.
Graph edges: "used same device", "transacted with same agent", "shared IP".
Algorithm: GraphSAGE (inductive — handles new nodes without full retrain).
Latency: 200-500ms (graph traversal), fully async/post-decision.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import structlog

log = structlog.get_logger(__name__)


@dataclass
class FraudRingResult:
    txn_id: str
    is_fraud_ring: bool
    ring_score: float          # 0-1
    linked_entity_ids: list[str]
    ring_size: int


class FraudRingDetector:
    """
    GraphSAGE-based fraud ring detector.

    Runs async post-decision. Builds local subgraph from transaction
    context, runs GNN inference, propagates ring membership.

    In production:
    - Graph stored in a graph DB (e.g. Neo4j) or edge list in Redis
    - Model: torch_geometric.nn.SAGEConv (2 layers, inductive)
    - Retrained weekly on confirmed fraud ring labels
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        self._model = None
        self._model_path = model_path
        self._loaded = False

    def load(self) -> None:
        try:
            import torch
            from torch_geometric.nn import GraphSAGE
            # In production: load trained GraphSAGE checkpoint
            # self._model = GraphSAGE(in_channels=32, hidden_channels=64, num_layers=2, out_channels=1)
            # checkpoint = torch.load(self._model_path, weights_only=True)
            # self._model.load_state_dict(checkpoint["state_dict"])
            self._loaded = True
            log.info("gnn_loaded", model_path=self._model_path)
        except ImportError:
            log.warning("torch_geometric_not_installed", detail="GNN disabled")
        except Exception as e:
            log.error("gnn_load_failed", error=str(e))

    async def detect_ring(
        self,
        customer_id_hash: str,
        agent_id: Optional[str],
        device_id_hash: Optional[str],
        card_token: Optional[str],
        txn_id: str,
    ) -> FraudRingResult:
        """
        Run fraud ring detection on 2-hop neighborhood of this transaction.
        Called async after scoring response is returned.
        """
        if not self._loaded:
            return FraudRingResult(
                txn_id=txn_id,
                is_fraud_ring=False,
                ring_score=0.0,
                linked_entity_ids=[],
                ring_size=0,
            )

        try:
            # 1. Build local subgraph (2-hop around customer + agent + device)
            subgraph = await self._build_subgraph(
                customer_id_hash, agent_id, device_id_hash, card_token
            )

            # 2. GNN inference on subgraph
            ring_score = await self._run_gnn(subgraph)

            # 3. Threshold: ring_score > 0.7 → flag as fraud ring
            is_ring = ring_score > 0.7
            linked = subgraph.get("linked_entities", [])

            if is_ring:
                log.warning(
                    "fraud_ring_detected",
                    txn_id=txn_id,
                    ring_score=round(ring_score, 3),
                    ring_size=len(linked),
                    agent_id=agent_id,
                )

            return FraudRingResult(
                txn_id=txn_id,
                is_fraud_ring=is_ring,
                ring_score=ring_score,
                linked_entity_ids=linked,
                ring_size=len(linked),
            )

        except Exception as e:
            log.error("gnn_detect_failed", txn_id=txn_id, error=str(e))
            return FraudRingResult(txn_id=txn_id, is_fraud_ring=False,
                                   ring_score=0.0, linked_entity_ids=[], ring_size=0)

    async def _build_subgraph(
        self,
        customer_id_hash: str,
        agent_id: Optional[str],
        device_id_hash: Optional[str],
        card_token: Optional[str],
    ) -> dict:
        """
        Query graph DB for 2-hop neighborhood.
        Stub: in production, query Neo4j or Redis edge list.
        """
        return {
            "nodes": [customer_id_hash, agent_id, device_id_hash],
            "edges": [],
            "linked_entities": [],
        }

    async def _run_gnn(self, subgraph: dict) -> float:
        """
        Run GraphSAGE inference on subgraph.
        Stub: returns 0.0 until model is loaded.
        """
        if self._model is None:
            return 0.0
        # In production: convert subgraph → PyG Data object → model forward pass
        return 0.0
