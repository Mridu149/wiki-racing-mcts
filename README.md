# Wiki Racing Agent using Customized Monte Carlo Tree Search (MCTS)

An intelligent search agent that autonomously plays **Wiki Racing**—navigating from one Wikipedia article to another by following only hyperlinks—using a customized **Monte Carlo Tree Search (MCTS)** algorithm enhanced with semantic embeddings, a transposition table, hub-page bias, and bidirectional backlinks.

Includes both:

* **Offline Evaluation Suite** using the Stanford SNAP Wikispeedia dataset for fast, reproducible benchmarking against classical search baselines.

* **Live Wikipedia Web Demo** with SQLite caching, real-time hop verification (showing the exact clickable anchor text and snippet from Wikipedia), and an interactive SVG search animation.

## Key Features

* **PUCT with Semantic Priors:** Ranks outgoing links using cosine similarity between article titles embedded via `all-MiniLM-L6-v2` (`fastembed` ONNX runtime—no PyTorch required).

* **Heuristic-Guided Rollouts & Shaped Rewards:** Replaces blind random walks with $\epsilon$-greedy semantic rollouts and shaped rewards to overcome sparse terminal signals.

* **Transposition Table:** Shares visit counts ($N$) and value estimates ($W$) across different paths that converge on the same Wikipedia article.

* **Hub-Page Bias & Depth-Adaptive Exploration:** Optionally favors high-degree bridge articles (e.g., countries, years) and decays the exploration constant $c$ with depth.

* **Bidirectional Backlink Frontier:** Tracks 1-hop backlinks from the target article so forward rollouts and moves can immediately bridge to the target.

* **Interactive Web Demo:** Built with Python's standard `http.server` + vanilla HTML/CSS/SVG. Animates the MCTS search stage-by-stage (showing visit counts `N` and mean values `Q`) and verifies every hop against live Wikipedia HTML.

## Offline Ablation Results (300 Random Pairs)

Evaluated on 300 reachable `(start, target)` pairs from the **Stanford SNAP Wikispeedia** graph (\~4,600 articles, \~119,000 directed links) under a fixed 50-simulation budget per move:

| Agent | Success % | Avg Hops | Len / Optimal | Avg Pages Expanded | Avg Time (ms) | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Bi-BFS (Optimal Reference)** | 100.0% | 3.14 | 1.00x | 5.9 | 0.02 | 
| **Random Walk** | 0.3% | 11.00 | 3.67x | 15.0 | 0.04 | 
| **Greedy Best-First** | 63.7% | 5.57 | 1.89x | 9.0 | 0.12 | 
| **Vanilla MCTS (50 sims)** | 76.7% | 5.11 | 1.70x | 3585.7 | 13.79 | 
| **MCTS + Prior (no TT)** | 82.0% | 4.59 | 1.55x | 1273.8 | 20.99 | 
| **MCTS + Prior + TT** | 83.0% | 4.29 | 1.44x | 1191.1 | 20.15 | 
| **MCTS + Prior + TT + Hub** | 84.0% | 4.27 | 1.42x | 1148.6 | 20.50 | 
| **Full MCTS (+BiDir +AdaptC)** | **96.0%** | **3.67** | **1.16x** | **433.7** | **8.74** | 

## Project Structure

```
wiki-racing/
├── data/
│   ├── test_pairs.json          # 300 fixed benchmark pairs with ground-truth optimal lengths
│   └── ablation_results.csv     # Saved ablation study metrics
├── scripts/
│   ├── generate_test_pairs.py   # Samples reachable benchmark pairs via Bi-BFS
│   └── precompute_embeddings.py # Precomputes L2-normalized MiniLM embeddings for offline graph
├── src/
│   ├── env/
│   │   ├── offline.py           # SNAP Wikispeedia graph loader + page filter
│   │   └── live_api.py          # Live Wikipedia Action API + SQLite cache + hop verifier
│   ├── heuristics/
│   │   ├── semantic.py          # Fast NumPy dot-product similarity (offline)
│   │   └── live_semantic.py     # On-the-fly batched embedding cache (live)
│   ├── agents/
│   │   ├── baselines.py         # Bi-BFS, Random Walk, Greedy Best-First
│   │   ├── mcts_vanilla.py      # Standard UCT MCTS with random rollouts
│   │   └── mcts_custom.py       # Customizable PUCT MCTS + trace logging
│   └── eval/
│       ├── benchmark.py         # Quick benchmark runner
│       └── ablations.py         # Full 300-pair ablation suite
├── web/
│   ├── index.html               # Web UI + animated SVG search tree
│   └── style.css                # Clean styling
├── demo.py                      # Interactive CLI demo (live Wikipedia)
└── web_demo.py                  # Local web server for the browser demo

```

## Setup & Installation

No API keys or `.env` files are required—both the Wikipedia Action API and `fastembed` are free and unauthenticated.

### 1. Clone and create a virtual environment

```
git clone <https://github.com/Mridu149/wiki-racing-mcts>
cd wiki-racing
python3 -m venv .venv
source .venv/bin/activate

```

### 2. Install dependencies

```
pip install --no-cache-dir numpy scipy requests tqdm pandas matplotlib fastembed

```

## Running the Live Demos

### Option A: Web Demo (Recommended)

```
python3 web_demo.py

```

Open **`http://127.0.0.1:8000`** in your browser. Enter any two Wikipedia articles (e.g., `Origami` → `Mitochondrion`) to watch the MCTS search animation and verify the clickable links on each page.

### Option B: Terminal CLI Demo

```
python3 demo.py

```

> **Note:** Fetched Wikipedia link lists are cached locally in `data/wiki_cache.db` (SQLite) so repeated or overlapping queries run near-instantly without hitting the Wikipedia API again.

## Reproducing Offline Benchmarks & Ablations

If you want to re-run the offline SNAP Wikispeedia experiments:

1. **Download the SNAP Wikispeedia dataset (\~9.5 MB):**

   ```
   curl -L https://snap.stanford.edu/data/wikispeedia/wikispeedia_paths-and-graph.tar.gz -o data/wikispeedia.tar.gz
   tar -xzf data/wikispeedia.tar.gz -C data/
   rm data/wikispeedia.tar.gz
   
   ```

2. **Precompute offline embeddings:**

   ```
   python3 -m scripts.precompute_embeddings
   
   ```

3. **Run the full ablation suite:**

   ```
   python3 -m src.eval.ablations
   
   ```