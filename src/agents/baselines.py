# src/agents/baselines.py
from collections import deque
from dataclasses import dataclass
import random
import time
from src.heuristics.semantic import SemanticHeuristic
from src.env.offline import OfflineWikiGraph


@dataclass
class SearchResult:
    success: bool
    path: list[int]
    pages_expanded: int
    runtime_sec: float


def bidirectional_bfs(graph: OfflineWikiGraph, start: int, target: int) -> SearchResult:
    """Optimal shortest-path baseline using forward links and backlinks."""
    t0 = time.perf_counter()
    if start == target:
        return SearchResult(True, [start], 0, time.perf_counter() - t0)

    # parent maps: node -> predecessor in forward / successor in backward
    fwd_parent: dict[int, int | None] = {start: None}
    bwd_parent: dict[int, int | None] = {target: None}

    fwd_queue = deque([start])
    bwd_queue = deque([target])
    expanded = 0

    def reconstruct(meeting: int) -> list[int]:
        path_fwd = []
        curr: int | None = meeting
        while curr is not None:
            path_fwd.append(curr)
            curr = fwd_parent[curr]
        path_fwd.reverse()

        path_bwd = []
        curr = bwd_parent[meeting]
        while curr is not None:
            path_bwd.append(curr)
            curr = bwd_parent[curr]

        return path_fwd + path_bwd

    while fwd_queue and bwd_queue:
        # Always expand the smaller frontier
        if len(fwd_queue) <= len(bwd_queue):
            for _ in range(len(fwd_queue)):
                u = fwd_queue.popleft()
                expanded += 1
                for v in graph.get_links(u):
                    if v not in fwd_parent:
                        fwd_parent[v] = u
                        if v in bwd_parent:
                            return SearchResult(True, reconstruct(v), expanded, time.perf_counter() - t0)
                        fwd_queue.append(v)
        else:
            for _ in range(len(bwd_queue)):
                u = bwd_queue.popleft()
                expanded += 1
                for v in graph.get_backlinks(u):
                    if v not in bwd_parent:
                        bwd_parent[v] = u
                        if v in fwd_parent:
                            return SearchResult(True, reconstruct(v), expanded, time.perf_counter() - t0)
                        bwd_queue.append(v)

    return SearchResult(False, [], expanded, time.perf_counter() - t0)


def random_walk(
    graph: OfflineWikiGraph,
    start: int,
    target: int,
    max_steps: int = 20,
    rng: random.Random | None = None,
) -> SearchResult:
    """Random walk baseline avoiding immediate revisits."""
    t0 = time.perf_counter()
    rng = rng or random.Random()
    curr = start
    path = [curr]
    visited = {curr}
    expanded = 0

    for _ in range(max_steps):
        if curr == target:
            return SearchResult(True, path, expanded, time.perf_counter() - t0)

        neighbors = graph.get_links(curr)
        expanded += 1
        if not neighbors:
            break

        unvisited = [n for n in neighbors if n not in visited]
        nxt = rng.choice(unvisited) if unvisited else rng.choice(neighbors)
        path.append(nxt)
        visited.add(nxt)
        curr = nxt

    success = curr == target
    return SearchResult(success, path if success else [], expanded, time.perf_counter() - t0)

def greedy_best_first(
    graph: OfflineWikiGraph,
    heuristic,
    start: int,
    target: int,
    max_steps: int = 15,
) -> SearchResult:
    """Always follows the unvisited outgoing link most similar to the target."""
    t0 = time.perf_counter()
    curr = start
    path = [curr]
    visited = {curr}
    expanded = 0

    for _ in range(max_steps):
        if curr == target:
            return SearchResult(True, path, expanded, time.perf_counter() - t0)

        neighbors = graph.get_links(curr)
        expanded += 1
        if not neighbors:
            break
        if target in neighbors:
            path.append(target)
            return SearchResult(True, path, expanded, time.perf_counter() - t0)

        unvisited = [n for n in neighbors if n not in visited]
        if not unvisited:
            break

        sims = heuristic.similarities_batch(unvisited, target)
        nxt = unvisited[int(sims.argmax())]
        path.append(nxt)
        visited.add(nxt)
        curr = nxt

    success = curr == target
    return SearchResult(success, path if success else [], expanded, time.perf_counter() - t0)
