# browser_replay.py
import random
import time
from urllib.parse import quote, unquote, urlparse
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright

from src.env.live_api import LiveWikiGraph
from src.heuristics.live_semantic import LiveSemanticHeuristic
from src.agents.mcts_custom import custom_mcts


def replay_in_browser(path: list[str], executable_path: str | None = None) -> None:
    """Visually click through the discovered Wikipedia path in a real browser."""
    with sync_playwright() as p:
        # Keep the browser visible, but do not artificially slow every action.
        launch_args = {"headless": False, "slow_mo": 0}
        if executable_path:
            launch_args["executable_path"] = executable_path

        browser = p.chromium.launch(**launch_args)
        page = browser.new_page(viewport={"width": 1280, "height": 800})

        start_url = f"https://en.wikipedia.org/wiki/{quote(path[0].replace(' ', '_'))}"
        print(f"\nOpening: {path[0]}")
        page.goto(start_url, wait_until="domcontentloaded")

        for i in range(len(path) - 1):
            src, dst = path[i], path[i + 1]
            dst_href = f"/wiki/{quote(dst.replace(' ', '_'))}"

            # There may be several matching anchors: navboxes and hidden mobile
            # menus often occur before the real article-body link in the DOM.
            candidates = page.locator("#mw-content-text a[href*='/wiki/']")
            locator = None
            for j in range(candidates.count()):
                candidate = candidates.nth(j)
                if not candidate.is_visible():
                    continue
                href = candidate.get_attribute("href") or ""
                title = unquote(urlparse(href).path.removeprefix("/wiki/")).replace("_", " ")
                link_title = candidate.get_attribute("title") or ""
                if title == dst or link_title == dst:
                    locator = candidate
                    break

            clicked = False
            if locator is not None:
                print(f"Hop {i + 1}: Clicking '{dst}' on '{src}'...")
                old_url = page.url
                try:
                    locator.scroll_into_view_if_needed(timeout=5000)
                    locator.evaluate("""(el) => {
                        el.style.backgroundColor = '#ffeb3b';
                        el.style.outline = '3px solid #d32f2f';
                        el.style.borderRadius = '3px';
                        el.style.padding = '2px 4px';
                    }""")
                    # Briefly show the highlight without holding up the replay.
                    time.sleep(0.1)
                    locator.click(timeout=5000)
                    page.wait_for_load_state("domcontentloaded", timeout=10000)
                    clicked = page.url != old_url
                except (PlaywrightTimeoutError, RuntimeError):
                    # A sticky element or animation can intercept a normal click.
                    # Force-click once, then verify that navigation occurred.
                    try:
                        locator.click(force=True, timeout=3000)
                        page.wait_for_load_state("domcontentloaded", timeout=10000)
                        clicked = page.url != old_url
                    except (PlaywrightTimeoutError, RuntimeError):
                        clicked = False

            if not clicked:
                # Handles hidden links, intercepted clicks, redirects, and pages
                # where Wikipedia rendered a different DOM than expected.
                print(f"Hop {i + 1}: Click unavailable, navigating directly to '{dst}'...")
                page.goto(
                    f"https://en.wikipedia.org/wiki/{quote(dst.replace(' ', '_'))}",
                    wait_until="domcontentloaded",
                    timeout=20000,
                )
            # The navigation wait above is sufficient; avoid an extra fixed delay.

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
        # Live API calls are expensive and rate-limited; a small budget is
        # sufficient for a browser demonstration and keeps requests paced.
        simulations=5,
        max_game_steps=10,
        rollout_depth=1,
        top_k=5,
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
