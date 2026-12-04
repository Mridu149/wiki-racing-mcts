# web_demo.py
import json
import random
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from src.env.live_api import LiveWikiGraph
from src.heuristics.live_semantic import LiveSemanticHeuristic
from src.agents.mcts_custom import custom_mcts

WEB_DIR = Path("web")

print("Loading Live Wikipedia MCTS Agent...")
GRAPH = LiveWikiGraph()
HEURISTIC = LiveSemanticHeuristic(GRAPH)


class WikiRaceHandler(BaseHTTPRequestHandler):
    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", (WEB_DIR / "index.html").read_bytes())
        elif self.path == "/style.css":
            self._send(200, "text/css; charset=utf-8", (WEB_DIR / "style.css").read_bytes())
        else:
            self._send(404, "text/plain", b"Not Found")

    def do_POST(self) -> None:
        if self.path != "/api/race":
            self._send(404, "application/json", b'{"error": "Not found"}')
            return

        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        start_q = payload.get("start", "").strip()
        target_q = payload.get("target", "").strip()

        start_title = GRAPH.resolve_title(start_q)
        target_title = GRAPH.resolve_title(target_q)
        if not start_title or not target_title:
            msg = json.dumps({"error": "Could not find one of those articles on Wikipedia."}).encode()
            self._send(400, "application/json", msg)
            return

        start_id = GRAPH.get_or_create_id(start_title)
        target_id = GRAPH.get_or_create_id(target_title)

        api_before = GRAPH.api_calls
        cache_before = GRAPH.cache_hits
        trace: list[dict] = []

        res = custom_mcts(
            GRAPH,
            HEURISTIC,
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
            trace=trace,
        )

        titles = [GRAPH.id_to_title[nid] for nid in res.path] if res.success else [start_title]
        verifications = []
        if res.success:
            for i in range(len(titles) - 1):
                src, dst = titles[i], titles[i + 1]
                info = GRAPH.verify_hop(src, dst)
                verifications.append({"src": src, "dst": dst, **info})

        formatted_trace = [
            {
                "current": GRAPH.id_to_title[step["current"]],
                "type": step["type"],
                "chosen": [GRAPH.id_to_title[nid] for nid in step["chosen"]],
                "candidates": [
                    {
                        "title": GRAPH.id_to_title[c["id"]],
                        "visits": c["visits"],
                        "value": c["value"],
                        "prior": c["prior"],
                    }
                    for c in step["candidates"]
                ],
            }
            for step in trace
        ]

        out = {
            "success": res.success,
            "path": titles,
            "hops": max(0, len(titles) - 1),
            "runtime_sec": res.runtime_sec,
            "pages_expanded": res.pages_expanded,
            "api_calls": GRAPH.api_calls - api_before,
            "cache_hits": GRAPH.cache_hits - cache_before,
            "verifications": verifications,
            "trace": formatted_trace,
        }
        self._send(200, "application/json", json.dumps(out).encode("utf-8"))


if __name__ == "__main__":
    host, port = "127.0.0.1", 8000
    print(f"Open http://{host}:{port} in your browser (Ctrl+C to stop)")
    HTTPServer((host, port), WikiRaceHandler).serve_forever()
