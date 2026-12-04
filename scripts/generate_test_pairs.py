# scripts/generate_test_pairs.py
import json
import random
from pathlib import Path

from src.env.offline import OfflineWikiGraph
from src.agents.baselines import bidirectional_bfs


def main(num_pairs: int = 300, seed: int = 42) -> None:
    graph = OfflineWikiGraph()
    rng = random.Random(seed)
    n = graph.num_nodes()

    pairs = []
    seen = set()

    while len(pairs) < num_pairs:
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u == v or (u, v) in seen:
            continue

        res = bidirectional_bfs(graph, u, v)
        if res.success and len(res.path) - 1 >= 2:
            seen.add((u, v))
            pairs.append({
                "start_id": u,
                "target_id": v,
                "start_title": graph.id_to_title[u],
                "target_title": graph.id_to_title[v],
                "optimal_len": len(res.path) - 1,
                "bibfs_expanded": res.pages_expanded,
            })

    out_path = Path("data/test_pairs.json")
    out_path.write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    avg_opt = sum(p["optimal_len"] for p in pairs) / len(pairs)
    print(f"Saved {len(pairs)} test pairs to {out_path} (avg optimal length: {avg_opt:.2f} hops).")


if __name__ == "__main__":
    main()
