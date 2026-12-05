# src/env/live_api.py
import json
import sqlite3
import time
from pathlib import Path
import requests
import html
import re


API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "WikiRacingMCTS-StudentProject/1.0 (educational use)"}
FILTER_PREFIXES = ("List of ", "Category:", "File:", "Help:", "Portal:", "Wikipedia:", "Template:")


def is_valid_live_title(title: str) -> bool:
    if title.startswith(FILTER_PREFIXES):
        return False
    if "(disambiguation)" in title.lower():
        return False
    return True


class LiveWikiGraph:
    def __init__(self, cache_db: str = "data/wiki_cache.db"):
        Path(cache_db).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(cache_db)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS links_cache (title TEXT PRIMARY KEY, links TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS backlinks_cache (title TEXT PRIMARY KEY, backlinks TEXT)"
        )
        self.conn.commit()

        self.id_to_title: list[str] = []
        self.title_to_id: dict[str, int] = {}
        self.api_calls = 0
        self.cache_hits = 0
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._last_request_at = 0.0
        self._min_request_interval = 0.25

    def _api_json(self, params: dict) -> dict:
        """Call the Wikipedia API and return JSON with useful failure handling."""
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                elapsed = time.monotonic() - self._last_request_at
                if elapsed < self._min_request_interval:
                    time.sleep(self._min_request_interval - elapsed)
                self._last_request_at = time.monotonic()
                response = self.session.get(API_URL, params=params, timeout=10)
                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        delay = float(retry_after) if retry_after else 2 ** attempt
                    except ValueError:
                        delay = 2 ** attempt
                    if attempt < 2:
                        time.sleep(min(max(delay, 1.0), 30.0))
                        continue
                response.raise_for_status()
                try:
                    payload = response.json()
                except ValueError as exc:
                    preview = response.text[:160].replace("\n", " ")
                    raise RuntimeError(
                        f"Wikipedia API returned non-JSON data (HTTP {response.status_code}): {preview!r}"
                    ) from exc
                if not isinstance(payload, dict):
                    raise RuntimeError("Wikipedia API returned an unexpected JSON payload")
                return payload
            except (requests.RequestException, RuntimeError) as exc:
                last_error = exc
                if attempt < 2 and isinstance(exc, requests.RequestException):
                    time.sleep(2 ** attempt)
                    continue
                break
        if last_error is not None:
            raise last_error
        raise RuntimeError("Wikipedia API request failed without a response")

    def get_or_create_id(self, title: str) -> int:
        if title not in self.title_to_id:
            idx = len(self.id_to_title)
            self.title_to_id[title] = idx
            self.id_to_title.append(title)
        return self.title_to_id[title]

    def resolve_title(self, query: str) -> str | None:
        """Resolve redirects/capitalization to the canonical Wikipedia title."""
        params = {
            "action": "query",
            "titles": query,
            "redirects": 1,
            "format": "json",
        }
        resp = self._api_json(params)
        pages = resp.get("query", {}).get("pages", {})
        for page in pages.values():
            if "missing" not in page:
                return page["title"]
        return None

    def get_links(self, node_id: int) -> list[int]:
        title = self.id_to_title[node_id]
        row = self.conn.execute("SELECT links FROM links_cache WHERE title = ?", (title,)).fetchone()
        if row:
            self.cache_hits += 1
            titles = json.loads(row[0])
        else:
            self.api_calls += 1
            params = {
                "action": "query",
                "titles": title,
                "prop": "links",
                "plnamespace": 0,
                "pllimit": "max",
                "format": "json",
            }
            resp = self._api_json(params)
            pages = resp.get("query", {}).get("pages", {})
            raw_links = []
            for page in pages.values():
                for lk in page.get("links", []):
                    t = lk["title"]
                    if is_valid_live_title(t) and t != title:
                        raw_links.append(t)
            titles = raw_links
            self.conn.execute(
                "INSERT OR REPLACE INTO links_cache (title, links) VALUES (?, ?)",
                (title, json.dumps(titles)),
            )
            self.conn.commit()

        return [self.get_or_create_id(t) for t in titles]

    def get_backlinks(self, node_id: int) -> list[int]:
        title = self.id_to_title[node_id]
        row = self.conn.execute(
            "SELECT backlinks FROM backlinks_cache WHERE title = ?", (title,)
        ).fetchone()
        if row:
            self.cache_hits += 1
            titles = json.loads(row[0])
        else:
            self.api_calls += 1
            params = {
                "action": "query",
                "list": "backlinks",
                "bltitle": title,
                "blnamespace": 0,
                "bllimit": "max",
                "format": "json",
            }
            resp = self._api_json(params)
            raw_bls = [
                bl["title"]
                for bl in resp.get("query", {}).get("backlinks", [])
                if is_valid_live_title(bl["title"]) and bl["title"] != title
            ]
            titles = raw_bls
            self.conn.execute(
                "INSERT OR REPLACE INTO backlinks_cache (title, backlinks) VALUES (?, ?)",
                (title, json.dumps(titles)),
            )
            self.conn.commit()

        return [self.get_or_create_id(t) for t in titles]

    def verify_hop(self, src_title: str, dst_title: str) -> dict:
        """Fetch rendered HTML of src_title and find the exact anchor text linking to dst_title."""
        params = {
            "action": "parse",
            "page": src_title,
            "prop": "text",
            "format": "json",
            "formatversion": 2,
        }
        resp = self._api_json(params)
        page_html = resp.get("parse", {}).get("text", "")

        # Match <a ... title="dst_title" ...>anchor text</a>
        escaped = re.escape(dst_title)
        pattern = re.compile(
            rf'<a\b[^>]*\btitle="{escaped}"[^>]*>(.*?)</a>',
            re.IGNORECASE | re.DOTALL,
        )
        match = pattern.search(page_html)
        url = f"https://en.wikipedia.org/wiki/{src_title.replace(' ', '_')}"

        if not match:
            return {"found": False, "anchor": None, "snippet": None, "url": url}

        anchor = html.unescape(re.sub(r"<[^>]+>", "", match.group(1))).strip()

        # Extract a clean ~140-char plain-text snippet around the link
        start = max(0, match.start() - 120)
        end = min(len(page_html), match.end() + 120)
        raw_snippet = page_html[start:end]
        clean_snippet = html.unescape(re.sub(r"<[^>]+>", "", raw_snippet))
        clean_snippet = re.sub(r"\s+", " ", clean_snippet).strip()

        return {"found": True, "anchor": anchor, "snippet": f"...{clean_snippet}...", "url": url}
