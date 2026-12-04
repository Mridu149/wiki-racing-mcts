# demo.py
import random
from src.env.live_api import LiveWikiGraph
from src.heuristics.live_semantic import LiveSemanticHeuristic
from src.agents.mcts_custom import custom_mcts


def main() -> None:
    print("Loading Live Wikipedia MCTS Agent...")
    graph = LiveWikiGraph()
    heuristic = LiveSemanticHeuristic(graph)
    print("Ready! (Type 'quit' to exit)\n")

    while True:
        start_q = input("Start article  (e.g. Assam): ").strip()
        if start_q.lower() in ("quit", "exit", "q"):
            break
        target_q = input("Target article (e.g. Moon landing): ").strip()
        if target_q.lower() in ("quit", "exit", "q"):
            break

        start_title = graph.resolve_title(start_q)
        target_title = graph.resolve_title(target_q)
        if not start_title or not target_title:
            print("Could not find one of those articles on Wikipedia. Try again.\n")
            continue

        start_id = graph.get_or_create_id(start_title)
        target_id = graph.get_or_create_id(target_title)

        api_before = graph.api_calls
        cache_before = graph.cache_hits
        print(f"\nRacing: {start_title}  --->  {target_title} ...")

        res = custom_mcts(
            graph,
            heuristic,
            start_id,
            target_id,
            simulations=15,
            max_game_steps=10,
            rollout_depth=2,
            top_k=10,
            use_prior=True,
            use_guided_rollout=True,
            use_tt=True,
            use_hub_bias=False,
            use_adaptive_c=True,
            use_bidirectional=True,
            rng=random.Random(42),
        )

        api_used = graph.api_calls - api_before
        cache_used = graph.cache_hits - cache_before

        if res.success:
            titles = [graph.id_to_title[nid] for nid in res.path]
            print(f"\nSUCCESS in {len(titles) - 1} hops ({res.runtime_sec:.2f}s):")
            print("  " + " -> ".join(titles))
            print("\nHop Verification:")
            for i in range(len(titles) - 1):
                src, dst = titles[i], titles[i + 1]
                info = graph.verify_hop(src, dst)
                if info["found"]:
                    print(f"  [{i + 1}] {src} -> {dst}")
                    print(f"      Link text : \"{info['anchor']}\"")
                    print(f"      Context   : {info['snippet']}")
                    print(f"      Page URL  : {info['url']}")
                else:
                    print(f"  [{i + 1}] {src} -> {dst} (link via redirect/template; check {info['url']})")
        else:
            print(f"\nFAILED to reach target within step limit ({res.runtime_sec:.2f}s).")

        print(f"\nStats: {res.pages_expanded} expansions | {api_used} live API calls | {cache_used} SQLite cache hits\n")


if __name__ == "__main__":
    main()
