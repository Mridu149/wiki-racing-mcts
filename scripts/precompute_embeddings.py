# scripts/precompute_embeddings.py
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding

from src.env.offline import OfflineWikiGraph


def main() -> None:
    graph = OfflineWikiGraph()
    # Replace underscores with spaces so the embedding model reads natural titles
    titles = [t.replace("_", " ") for t in graph.id_to_title]

    print(f"Encoding {len(titles)} article titles with all-MiniLM-L6-v2...")
    model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    embeddings = np.array(list(model.embed(titles)), dtype=np.float32)

    # L2-normalize so cosine similarity is just a dot product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, 1e-12, None)

    out_path = Path("data/embeddings.npy")
    np.save(out_path, embeddings)
    print(f"Saved embeddings with shape {embeddings.shape} to {out_path}")


if __name__ == "__main__":
    main()
