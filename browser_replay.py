# browser_replay.py
import random
import time
from urllib.parse import quote
from playwright.sync_api import sync_playwright

from src.env.live_api import LiveWikiGraph
from src.heuristics.live_semantic import LiveSemanticHeuristic
from src.agents.mcts_custom import custom_mcts


def replay_in_browser(path: list[str], executable_path: str | None = None) -> None:
    """Visually click through the discovered Wikipedia path in a real browser."""
    with sync_playwright() as p:
        launch_args = {"headless": False, "slow_mo": 400}
        if executable_path:
            launch_args["executable_path"] = executable_path

        browser = p.chromium.launch(**launch_args)
        page = browser.new_page(viewport={"width": 1280, "height": 800})

        start_url = f"https://en.wikipedia.org/wiki/{quote(path[0].replace(' ', '_'))}"
        print(f"\nOpening: {path[0]}")
        page.goto(start_url, wait_until="domcontentloaded")
        time.sleep(1.2)

        for i in range(len(path) - 1):
            src, dst = path[i], path[i + 1]
            dst_href = f"/wiki/{quote(dst.replace(' ', '_'))}"

            # Find the first visible link in the article body pointing to dst
            locator = page.locator(f'#mw-content-text a[href="{dst_href}"], #mw-content-text a[title="{dst}"]').first

            if locator.count() > 0:
                print(f"Hop {i + 1}: Clicking '{dst}' on '{src}'...")
                locator.scroll_into_view_if_needed()

                # Highlight the link so the audience can clearly see what gets clicked
                locator.evaluate("""(el) => {
                    el.style.backgroundColor = '#ffeb3b';
                    el.style.outline = '3px solid #d32f2f';
                    el.style.borderRadius = '3px';
                    el.style.padding = '2px 4px';
                }""")
                time.sleep(1.5)

                locator.click()
                page.wait_for_load_state("domcontentloaded")
                time.sleep(1.0)
            else:
                # Fallback if the link was inside a collapsed navbox or redirect
                print(f"Hop {i + 1}: Link hidden/redirected, navigating directly to '{dst}'...")
                page.goto(f"https://en.wikipedia.org/wiki/{quote(dst.replace(' ', '_'))}", wait_until="domcontentloaded")
                time.sleep(1.2)

        print(f"\nReached target: {path[-1]}! Close the browser window or press Enter here to exit.")
        input()
        browser.close()


def main() -> None:
    graph = LiveWikiGraph()
    heuristic = LiveSemanticHeuristic(graph)

    start_q = input("Start article  (e.g. Origami): ").strip()
    target_q = input("Target article (e.g. Mitochondrion): ").strip()

    start_title = graph.resolve_title(start_q)
    target_title = graph.resolve_title(target_q)
    if not start_title or not target_title:
        print("Could not find one of those articles on Wikipedia.")
        return

    print(f"Running MCTS: {start_title} -> {target_title} ...")
    res = custom_mcts(
        graph,
        heuristic,
        graph.get_or_create_id(start_title),
        graph.get_or_create_id(target_title),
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

    if not res.success:
        print("Agent did not reach the target within the step limit.")
        return

    path = [graph.id_to_title[nid] for nid in res.path]
    print("Path found:", " -> ".join(path))

    # If you use Chromium/Brave/etc. on Fedora, pass executable_path="/usr/bin/chromium"
    replay_in_browser(path)


if __name__ == "__main__":
    main()
