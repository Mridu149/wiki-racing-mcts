# src/agents/mcts_custom.py
import math
import random
import time
import numpy as np

from src.env.offline import OfflineWikiGraph
from src.heuristics.semantic import SemanticHeuristic
from src.agents.baselines import SearchResult


class PUCTNode:
    __slots__ = ("article_id", "parent", "children", "prior", "depth", "visits", "total_value", "untried_actions")

    def __init__(
        self,
        article_id: int,
        prior: float = 1.0,
        depth: int = 0,
        parent: "PUCTNode | None" = None,
    ):
        self.article_id = article_id
        self.parent = parent
        self.children: dict[int, PUCTNode] = {}
        self.prior = prior
        self.depth = depth
        self.visits: int = 0
        self.total_value: float = 0.0
        self.untried_actions: list[tuple[int, float]] | None = None


def _softmax(x: np.ndarray, temp: float = 0.15) -> np.ndarray:
    scaled = (x - np.max(x)) / max(temp, 1e-6)
    exps = np.exp(scaled)
    return exps / np.sum(exps)


def precompute_hub_scores(graph: OfflineWikiGraph) -> np.ndarray:
    """Normalized log out-degree in [0, 1] for hub-page bias."""
    degrees = np.array([len(graph.out_links[i]) for i in range(graph.num_nodes())], dtype=np.float32)
    log_deg = np.log1p(degrees)
    max_val = float(log_deg.max())
    return log_deg / max_val if max_val > 0 else log_deg


def custom_mcts(
    graph: OfflineWikiGraph,
    heuristic: SemanticHeuristic,
    start: int,
    target: int,
    simulations: int = 50,
    max_game_steps: int = 15,
    rollout_depth: int = 5,
    top_k: int = 15,
    c_puct: float = 1.4,
    use_prior: bool = True,
    use_guided_rollout: bool = True,
    use_tt: bool = True,
    use_hub_bias: bool = False,
    hub_weight: float = 0.15,
    hub_scores: np.ndarray | None = None,
    use_adaptive_c: bool = False,
    use_bidirectional: bool = False,
    rng: random.Random | None = None,
    trace: list[dict] | None = None,
) -> SearchResult:
    """Full Customizable MCTS supporting Phase 3 & Phase 4 ablations and optional trace logging."""
    t0 = time.perf_counter()
    rng = rng or random.Random()

    if use_hub_bias and hub_scores is None:
        hub_scores = precompute_hub_scores(graph)

    curr = start
    path = [curr]
    visited_game = {curr}
    expanded = 0

    # Bidirectional 1-hop backlink frontier from target
    target_backlinks: set[int] = set()
    if use_bidirectional:
        target_backlinks = set(graph.get_backlinks(target))
        expanded += 1

    tt: dict[int, list[float]] = {}

    def get_ranked_actions(node_id: int, exclude: set[int]) -> list[tuple[int, float]]:
        nonlocal expanded
        links = graph.get_links(node_id)
        expanded += 1
        valid = [n for n in links if n not in exclude]
        if not valid:
            return []

        if not use_prior:
            rng.shuffle(valid)
            p = 1.0 / len(valid)
            return [(n, p) for n in valid[:top_k]]

        scores = heuristic.similarities_batch(valid, target)
        if use_hub_bias and hub_scores is not None:
            scores = (1.0 - hub_weight) * scores + hub_weight * hub_scores[valid]

        if len(valid) > top_k:
            top_idx = np.argpartition(scores, -top_k)[-top_k:]
            valid = [valid[i] for i in top_idx]
            scores = scores[top_idx]

        order = np.argsort(scores)  # ascending so .pop() expands highest-prior first
        probs = _softmax(scores)
        return [(valid[i], float(probs[i])) for i in order]

    def puct_score(child: PUCTNode, parent_visits: int) -> float:
        if use_tt and child.article_id in tt:
            n, w = tt[child.article_id]
        else:
            n, w = child.visits, child.total_value

        q = (w / n) if n > 0 else 0.0
        c_eff = (c_puct / (1.0 + 0.25 * child.depth)) if use_adaptive_c else c_puct
        u = c_eff * child.prior * (math.sqrt(parent_visits + 1) / (1.0 + n))
        return q + u

    for _ in range(max_game_steps):
        if curr == target:
            return SearchResult(True, path, expanded, time.perf_counter() - t0)

        neighbors = graph.get_links(curr)
        expanded += 1
        if not neighbors:
            break

        # 1-hop win check
        if target in neighbors:
            if trace is not None:
                trace.append({
                    "current": curr,
                    "type": "direct_win",
                    "candidates": [{"id": target, "visits": 1, "value": 1.0, "prior": 1.0}],
                    "chosen": [target],
                })
            path.append(target)
            return SearchResult(True, path, expanded, time.perf_counter() - t0)

        # 2-hop win check via bidirectional backlinks
        if use_bidirectional:
            for n in neighbors:
                if n in target_backlinks:
                    if trace is not None:
                        trace.append({
                            "current": curr,
                            "type": "bidir_win",
                            "candidates": [{"id": n, "visits": 1, "value": 1.35, "prior": 1.0}],
                            "chosen": [n, target],
                        })
                    path.extend([n, target])
                    return SearchResult(True, path, expanded, time.perf_counter() - t0)

        root = PUCTNode(curr, depth=0)
        root.untried_actions = get_ranked_actions(curr, visited_game)
        if not root.untried_actions:
            break

        for _ in range(simulations):
            node = root
            sim_visited = set(visited_game)

            # 1. Selection
            while node.untried_actions is not None and not node.untried_actions and node.children:
                p_visits = tt[node.article_id][0] if (use_tt and node.article_id in tt) else node.visits
                node = max(node.children.values(), key=lambda ch: puct_score(ch, int(p_visits)))
                sim_visited.add(node.article_id)

            # 2. Expansion
            if node.article_id != target:
                if node.untried_actions is None:
                    node.untried_actions = get_ranked_actions(node.article_id, sim_visited)
                if node.untried_actions:
                    action_id, prior = node.untried_actions.pop()
                    sim_visited.add(action_id)
                    child = PUCTNode(action_id, prior=prior, depth=node.depth + 1, parent=node)
                    node.children[action_id] = child
                    node = child

            # 3. Simulation (Guided Rollout + Bidirectional Frontier Check)
            rollout_curr = node.article_id
            if rollout_curr == target:
                reward = 1.5
            elif use_bidirectional and rollout_curr in target_backlinks:
                reward = 1.35
            else:
                best_sim = heuristic.similarity(rollout_curr, target)
                hit_target = False
                for step in range(1, rollout_depth + 1):
                    r_links = graph.get_links(rollout_curr)
                    expanded += 1
                    if not r_links:
                        break
                    if target in r_links:
                        reward = 1.0 + (1.0 / (1.0 + step))
                        hit_target = True
                        break
                    if use_bidirectional and any(n in target_backlinks for n in r_links):
                        reward = 1.0 + (1.0 / (2.0 + step))
                        hit_target = True
                        break

                    unvisited_r = [n for n in r_links if n not in sim_visited]
                    if not unvisited_r:
                        break

                    if use_guided_rollout and rng.random() < 0.8:
                        sims = heuristic.similarities_batch(unvisited_r, target)
                        best_idx = int(sims.argmax())
                        rollout_curr = unvisited_r[best_idx]
                        if sims[best_idx] > best_sim:
                            best_sim = float(sims[best_idx])
                    else:
                        rollout_curr = rng.choice(unvisited_r)
                        s = heuristic.similarity(rollout_curr, target)
                        if s > best_sim:
                            best_sim = s
                    sim_visited.add(rollout_curr)

                if not hit_target:
                    reward = max(0.0, best_sim) * 0.5

            # 4. Backpropagation
            while node is not None:
                node.visits += 1
                node.total_value += reward
                if use_tt:
                    entry = tt.get(node.article_id)
                    if entry is None:
                        tt[node.article_id] = [1.0, reward]
                    else:
                        entry[0] += 1.0
                        entry[1] += reward
                node = node.parent

        if not root.children:
            break
        best_child = max(root.children.values(), key=lambda ch: (ch.visits, ch.total_value))
        if trace is not None:
            top_children = sorted(
                root.children.values(),
                key=lambda ch: (ch.visits, ch.total_value),
                reverse=True,
            )[:7]
            trace.append({
                "current": curr,
                "type": "mcts",
                "candidates": [
                    {
                        "id": ch.article_id,
                        "visits": ch.visits,
                        "value": round(ch.total_value / ch.visits, 3) if ch.visits else 0.0,
                        "prior": round(ch.prior, 3),
                    }
                    for ch in top_children
                ],
                "chosen": [best_child.article_id],
            })

        curr = best_child.article_id
        path.append(curr)
        visited_game.add(curr)

    success = curr == target
    return SearchResult(success, path if success else [], expanded, time.perf_counter() - t0)
