# src/eval/ablations.py
import json
import random
from pathlib import Path
import pandas as pd

from src.env.offline import OfflineWikiGraph
from src.heuristics.semantic import SemanticHeuristic
from src.agents.baselines import bidirectional_bfs, random_walk, greedy_best_first
from src.agents.mcts_vanilla import vanilla_mcts
from src.agents.mcts_custom import custom_mcts, precompute_hub_scores
from src.eval.benchmark import evaluate_agent


def main(limit: int = 300) -> None:
    graph = OfflineWikiGraph()
    heuristic = SemanticHeuristic()
    hub_scores = precompute_hub_scores(graph)
    pairs = json.loads(Path("data/test_pairs.json").read_text(encoding="utf-8"))[:limit]

    agents = [
        ("Bi-BFS (Optimal)", lambda s, t: bidirectional_bfs(graph, s, t)),
        ("Random Walk", lambda s, t: random_walk(graph, s, t, max_steps=15, rng=random.Random(42))),
        ("Greedy Best-First", lambda s, t: greedy_best_first(graph, heuristic, s, t, max_steps=15)),
        ("Vanilla MCTS (50 sims)", lambda s, t: vanilla_mcts(graph, s, t, simulations=50, rng=random.Random(42))),
        ("MCTS + Prior (no TT)", lambda s, t: custom_mcts(
            graph, heuristic, s, t, simulations=50, use_tt=False, rng=random.Random(42)
        )),
        ("MCTS + Prior + TT", lambda s, t: custom_mcts(
            graph, heuristic, s, t, simulations=50, use_tt=True, rng=random.Random(42)
        )),
        ("MCTS + Prior + TT + Hub", lambda s, t: custom_mcts(
            graph, heuristic, s, t, simulations=50, use_tt=True,
            use_hub_bias=True, hub_scores=hub_scores, rng=random.Random(42)
        )),
        ("Full MCTS (+BiDir +AdaptC)", lambda s, t: custom_mcts(
            graph, heuristic, s, t, simulations=50, use_tt=True,
            use_hub_bias=True, hub_scores=hub_scores,
            use_adaptive_c=True, use_bidirectional=True, rng=random.Random(42)
        )),
    ]

    rows = [evaluate_agent(name, fn, pairs) for name, fn in agents]
    df = pd.DataFrame(rows)

    out_csv = Path("data/ablation_results.csv")
    df.to_csv(out_csv, index=False)

    print(f"\nAblation Results ({len(pairs)} test pairs):")
    print(df.to_string(index=False))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main(limit=300)
