# src/env/live_api.py
import json
import sqlite3
from pathlib import Path
import requests
import html
import re


API_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "WikiRacingMCTS-StudentProject/1.0"}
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
        resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=10).json()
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
            resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=10).json()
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
            resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=10).json()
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
        resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=10).json()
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
