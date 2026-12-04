# src/agents/mcts_vanilla.py
import math
import random
import time

from src.env.offline import OfflineWikiGraph
from src.agents.baselines import SearchResult


class MCTSNode:
    __slots__ = ("article_id", "parent", "children", "visits", "total_value", "untried_actions")

    def __init__(self, article_id: int, untried_actions: list[int], parent: "MCTSNode | None" = None):
        self.article_id = article_id
        self.parent = parent
        self.children: dict[int, MCTSNode] = {}
        self.visits: int = 0
        self.total_value: float = 0.0
        self.untried_actions: list[int] = untried_actions

    def uct_score(self, c: float = 1.414) -> float:
        if self.visits == 0:
            return float("inf")
        exploit = self.total_value / self.visits
        explore = c * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploit + explore


def vanilla_mcts(
    graph: OfflineWikiGraph,
    start: int,
    target: int,
    simulations: int = 200,
    max_game_steps: int = 15,
    rollout_depth: int = 10,
    c: float = 1.414,
    rng: random.Random | None = None,
) -> SearchResult:
    """Vanilla MCTS using UCT selection and purely random rollouts."""
    t0 = time.perf_counter()
    rng = rng or random.Random()

    curr = start
    path = [curr]
    visited_game = {curr}
    expanded = 0

    for _ in range(max_game_steps):
        if curr == target:
            return SearchResult(True, path, expanded, time.perf_counter() - t0)

        neighbors = graph.get_links(curr)
        expanded += 1
        if not neighbors:
            break

        # Immediate win check if target is a direct link
        if target in neighbors:
            path.append(target)
            return SearchResult(True, path, expanded, time.perf_counter() - t0)

        # Filter out already-visited pages in the current game path
        valid_actions = [n for n in neighbors if n not in visited_game]
        if not valid_actions:
            break

        rng.shuffle(valid_actions)
        root = MCTSNode(curr, untried_actions=valid_actions)

        for _ in range(simulations):
            node = root
            sim_visited = set(visited_game)

            # 1. Selection
            while not node.untried_actions and node.children:
                node = max(node.children.values(), key=lambda ch: ch.uct_score(c))
                sim_visited.add(node.article_id)

            # 2. Expansion
            if node.article_id != target and node.untried_actions:
                action = node.untried_actions.pop()
                sim_visited.add(action)
                child_links = [n for n in graph.get_links(action) if n not in sim_visited]
                expanded += 1
                rng.shuffle(child_links)
                child = MCTSNode(action, untried_actions=child_links, parent=node)
                node.children[action] = child
                node = child

            # 3. Simulation (Random Rollout)
            reward = 0.0
            rollout_curr = node.article_id
            if rollout_curr == target:
                reward = 1.0
            else:
                for step in range(1, rollout_depth + 1):
                    r_links = graph.get_links(rollout_curr)
                    expanded += 1
                    if not r_links:
                        break
                    if target in r_links:
                        reward = 1.0 / (1.0 + step)
                        break
                    unvisited_r = [n for n in r_links if n not in sim_visited]
                    if not unvisited_r:
                        break
                    rollout_curr = rng.choice(unvisited_r)
                    sim_visited.add(rollout_curr)

            # 4. Backpropagation
            while node is not None:
                node.visits += 1
                node.total_value += reward
                node = node.parent

        # Pick the most-visited child as the next move
        if not root.children:
            break
        best_child = max(root.children.values(), key=lambda ch: (ch.visits, ch.total_value))
        curr = best_child.article_id
        path.append(curr)
        visited_game.add(curr)

    success = curr == target
    return SearchResult(success, path if success else [], expanded, time.perf_counter() - t0)
