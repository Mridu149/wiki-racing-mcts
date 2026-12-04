# src/heuristics/live_semantic.py
import numpy as np
from fastembed import TextEmbedding

from src.env.live_api import LiveWikiGraph


class LiveSemanticHeuristic:
    def __init__(self, graph: LiveWikiGraph):
        self.graph = graph
        self.model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.cache: dict[int, np.ndarray] = {}

    def _ensure_embedded(self, node_ids: list[int]) -> None:
        missing = [nid for nid in node_ids if nid not in self.cache]
        if not missing:
            return
        titles = [self.graph.id_to_title[nid] for nid in missing]
        vecs = np.array(list(self.model.embed(titles)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs = vecs / np.clip(norms, 1e-12, None)
        for nid, vec in zip(missing, vecs):
            self.cache[nid] = vec

    def similarity(self, node_id: int, target_id: int) -> float:
        self._ensure_embedded([node_id, target_id])
        return float(np.dot(self.cache[node_id], self.cache[target_id]))

    def similarities_batch(self, node_ids: list[int], target_id: int) -> np.ndarray:
        if not node_ids:
            return np.array([], dtype=np.float32)
        self._ensure_embedded(node_ids + [target_id])
        mat = np.stack([self.cache[nid] for nid in node_ids])
        return mat @ self.cache[target_id]
