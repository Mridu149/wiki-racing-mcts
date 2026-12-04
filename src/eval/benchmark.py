# src/eval/benchmark.py
import json
import random
from pathlib import Path
from tqdm import tqdm

from src.env.offline import OfflineWikiGraph
from src.agents.mcts_vanilla import vanilla_mcts
from src.heuristics.semantic import SemanticHeuristic
from src.agents.baselines import bidirectional_bfs, random_walk, greedy_best_first
from src.agents.mcts_custom import custom_mcts

def evaluate_agent(name: str, agent_fn, pairs: list[dict]) -> dict:
    successes = 0
    path_lens = []
    ratios = []
    expansions = []
    runtimes = []

    for p in tqdm(pairs, desc=name, leave=False):
        res = agent_fn(p["start_id"], p["target_id"])
        expansions.append(res.pages_expanded)
        runtimes.append(res.runtime_sec)
        if res.success:
            successes += 1
            hops = len(res.path) - 1
            path_lens.append(hops)
            ratios.append(hops / p["optimal_len"])

    n = len(pairs)
    return {
        "Agent": name,
        "Success %": f"{(successes / n) * 100:.1f}%",
        "Avg Hops": f"{sum(path_lens) / len(path_lens):.2f}" if path_lens else "N/A",
        "Len/Opt": f"{sum(ratios) / len(ratios):.2f}x" if ratios else "N/A",
        "Avg Expanded": f"{sum(expansions) / n:.1f}",
        "Avg Time (ms)": f"{(sum(runtimes) / n) * 1000:.2f}",
    }


def main(limit: int = 100) -> None:
    graph = OfflineWikiGraph()
    pairs = json.loads(Path("data/test_pairs.json").read_text(encoding="utf-8"))[:limit]

    heuristic = SemanticHeuristic()

    agents = [
        ("Bi-BFS (Optimal)", lambda s, t: bidirectional_bfs(graph, s, t)),
        ("Random Walk", lambda s, t: random_walk(graph, s, t, max_steps=15, rng=random.Random(42))),
        ("Greedy Best-First", lambda s, t: greedy_best_first(graph, heuristic, s, t, max_steps=15)),
        ("Vanilla MCTS (200 sims)", lambda s, t: vanilla_mcts(graph, s, t, simulations=200, rng=random.Random(42))),
        ("Custom MCTS (50 sims)", lambda s, t: custom_mcts(graph, heuristic, s, t, simulations=50, rng=random.Random(42))),
    ]

    rows = [evaluate_agent(name, fn, pairs) for name, fn in agents]

    print(f"\nBenchmark Results ({len(pairs)} test pairs):")
    header = f"{'Agent':<25} | {'Success %':>9} | {'Avg Hops':>8} | {'Len/Opt':>7} | {'Avg Expanded':>12} | {'Avg Time (ms)':>13}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['Agent']:<25} | {r['Success %']:>9} | {r['Avg Hops']:>8} | {r['Len/Opt']:>7} | "
            f"{r['Avg Expanded']:>12} | {r['Avg Time (ms)']:>13}"
        )


if __name__ == "__main__":
    main(limit=100)
