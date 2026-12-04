# src/env/offline.py
from pathlib import Path
from urllib.parse import unquote


FILTER_PREFIXES = (
    "List_of_", "Category:", "File:", "Help:", "Portal:", "Wikipedia:", "Template:"
)


def is_valid_article(raw_title: str) -> bool:
    """Filter out list, disambiguation, and meta pages."""
    if raw_title.startswith(FILTER_PREFIXES):
        return False
    if "(disambiguation)" in raw_title.lower():
        return False
    return True


class OfflineWikiGraph:
    def __init__(self, data_dir: str = "data/wikispeedia_paths-and-graph"):
        self.data_dir = Path(data_dir)
        self.id_to_title: list[str] = []
        self.title_to_id: dict[str, int] = {}
        self.out_links: list[list[int]] = []
        self.in_links: list[list[int]] = []

        self._load_articles()
        self._load_links()

    def _load_articles(self) -> None:
        articles_path = self.data_dir / "articles.tsv"
        with articles_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if not is_valid_article(line):
                    continue
                title = unquote(line)
                if title not in self.title_to_id:
                    idx = len(self.id_to_title)
                    self.title_to_id[title] = idx
                    self.id_to_title.append(title)

        n = len(self.id_to_title)
        self.out_links = [[] for _ in range(n)]
        self.in_links = [[] for _ in range(n)]

    def _load_links(self) -> None:
        links_path = self.data_dir / "links.tsv"
        with links_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    continue
                src = unquote(parts[0])
                dst = unquote(parts[1])
                if src in self.title_to_id and dst in self.title_to_id:
                    u = self.title_to_id[src]
                    v = self.title_to_id[dst]
                    if u != v:  # ignore self-loops
                        self.out_links[u].append(v)
                        self.in_links[v].append(u)

    def get_links(self, node_id: int) -> list[int]:
        return self.out_links[node_id]

    def get_backlinks(self, node_id: int) -> list[int]:
        return self.in_links[node_id]

    def num_nodes(self) -> int:
        return len(self.id_to_title)

    def num_edges(self) -> int:
        return sum(len(adj) for adj in self.out_links)


if __name__ == "__main__":
    g = OfflineWikiGraph()
    print(f"Loaded {g.num_nodes()} articles and {g.num_edges()} links.")

    # Show top 5 hub pages by out-degree
    top_hubs = sorted(range(g.num_nodes()), key=lambda i: len(g.out_links[i]), reverse=True)[:5]
    print("\nTop 5 hub pages (by out-degree):")
    for idx in top_hubs:
        print(f"  {g.id_to_title[idx]}: {len(g.out_links[idx])} out-links, {len(g.in_links[idx])} backlinks")
