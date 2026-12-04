# src/heuristics/semantic.py
import numpy as np


class SemanticHeuristic:
    def __init__(self, embeddings_path: str = "data/embeddings.npy"):
        self.embeddings: np.ndarray = np.load(embeddings_path)

    def similarity(self, node_id: int, target_id: int) -> float:
        return float(np.dot(self.embeddings[node_id], self.embeddings[target_id]))

    def similarities_batch(self, node_ids: list[int], target_id: int) -> np.ndarray:
        if not node_ids:
            return np.array([], dtype=np.float32)
        return self.embeddings[node_ids] @ self.embeddings[target_id]
