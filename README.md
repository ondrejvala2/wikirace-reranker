# wikirace-reranker

A small model that plays the Wikipedia game. Race it against any LLM.

The video: [My tiny AI beat GPT-5 at Wikipedia. Then I found out why.](https://youtu.be/e3rofWEUbi8)

The game: you get two Wikipedia pages. You get from the start to the target only by clicking links.
At most 30 clicks. It's the [LLM-WikiRace](https://arxiv.org/abs/2602.16902) benchmark: 450 games
on a Wikipedia snapshot with 549,232 pages, split into easy (200), medium (150) and hard (100).

My agent sees what the LLMs see: the current page title, the target title, the pages it visited and
the titles of the links shown (at most 50). No page text. No search. It's a small network on top of
frozen title embeddings, trained on my laptop CPU. It makes a click in about 1.2 to 1.6 ms.

## Quick start

Needs Linux or macOS, `git`, `unzip` and [uv](https://docs.astral.sh/uv/).

```bash
git clone --recursive https://github.com/ondrejvala2/wikirace-reranker
cd wikirace-reranker
./download.sh            # graph + all five models, about 1.5 GB
# ./download.sh --lite   # only Reranker 3000 (titles only), about 0.5 GB
```

The models live on Hugging Face: [bryo-labs/wikirace-reranker](https://huggingface.co/bryo-labs/wikirace-reranker).

Play the game from the video, Airscape to Bryodelphax (a tiny water bear):

```bash
uv run python scripts/play.py --model 5000 --split hard --game 6
```

Pick your own pages. Use exact titles (case sensitive). The 2025 snapshot is a filtered subset, so some big pages are missing (for example "Albert Einstein").

```bash
uv run python scripts/play.py --model 3000 --start "Pizza" --target "Octopus"
```

Race an LLM on the same game. Copy `.env.example` to `.env` and set your key first. Any
OpenAI-compatible API works (OpenAI, OpenRouter, a local Ollama or vLLM server). One LLM game makes
up to 30 API calls, and you pay for them.

```bash
uv run python scripts/play.py --model 5000 --split hard --game 6 --vs gpt-5
```

Or play it yourself first:

```bash
uv run python scripts/play.py --model 5000 --split hard --game 6 --vs-me
```

Every player gets the same game in the benchmark's own env, unmodified: same links, same order.

## The models

| Name | Config | What it knows |
| --- | --- | --- |
| Reranker 1000 | `ranker-a-v1` | titles only, learned from a teacher that has the full map |
| Reranker 2000 | `ranker-a-v2` | + one round of learning from its own mistakes (DAgger) |
| Reranker 3000 | `ranker-a-bge-v2` | + better title encoder. **The fair one: titles only** |
| Reranker 4000 | `ranker-c-v4-short` | + a rough link map, memorized from the graph |
| Reranker 5000 | `ranker-d-v2` | + a full link memory: 41.1M links, memorized from the graph |

The network itself is small (about 1.6 MB for Reranker 3000). Reranker 4000 and 5000 also need
tables of link vectors. For Reranker 5000 those are 422 MB.

## Results

Games solved in %, easy / medium / hard, 3 seeds, 95% Wilson CI in brackets.
LLM numbers are from the [paper](https://arxiv.org/abs/2602.16902).

| Player | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Greedy (closest title, no training) | 12.5 | 0.0 | 0.0 |
| Smart Greedy (+ never go back) | 40.5 | 5.3 | 0.0 |
| Reranker 1000 | 42.0 (35 to 49) | 9.3 (6 to 15) | 7.0 (3 to 14) |
| Reranker 2000 | 54.0 (47 to 61) | 17.3 (12 to 24) | 7.0 (3 to 14) |
| **Reranker 3000 (titles only)** | 62.0 (55 to 68) | 16.0 (11 to 23) | 13.0 (8 to 21) |
| Reranker 4000 (rough link map) | 83.5 (78 to 88) | 30.7 (24 to 38) | 14.0 (9 to 22) |
| **Reranker 5000 (full link memory)** | 100.0 (98 to 100) | 91.3 (86 to 95) | 49.0 (39 to 59) |
| GPT-5 Nano | 71.5 | 24.7 | 4.0 |
| GPT-5 | 92.5 | 60.0 | 15.0 |
| Gemini 3.1 (best LLM in the paper) | 96.0 | 69.8 | 29.0 |

Every model's config was frozen before its one benchmark run. Settings were picked on my own
validation games, never on benchmark games. All 450 benchmark start and target pages were left out
of training. Every model I ran is in `results/bench.md`, losers and research variants included.
Per game: `results/bench_games.csv`.

## Read this before you quote it

- **Reranker 5000 wins because it memorized this exact link graph.** That includes the links into
  the benchmark's target pages. It was trained on this one graph. The LLMs play zero-shot. So it's
  a specialist against generalists. It's not a smarter navigator.
- Take away the links of the test pages and the same recipe drops to 53.0 / 5.3 / 3.0.
- The fair, titles-only model (Reranker 3000) roughly ties GPT-5 on hard (13 vs 15, inside the
  CIs) and loses on easy and medium.
- It knows nothing outside this graph. A new Wikipedia snapshot means training again.
- Cost per click: about 1.2 to 1.6 ms on a laptop CPU vs 1.51 cents for GPT-5 (paper).

## Run the full benchmark

```bash
uv run python scripts/run_benchmark.py --policy ranker --config configs/ranker-d-v2.yaml --seeds 0 1 2
uv run python scripts/results_table.py
```

Game logs go to `results/raw/bench/`, the tables to `results/bench.md` and `results/bench_*.csv`.

## Layout

```
src/wikiagent/
  wikigraph.py   the graph with pages numbered 0..n-1
  policies.py    players: random, greedy, the Reranker's click rule
  ranker.py      the Reranker network and its frozen configs
  bench.py       plugs a player into the benchmark env, unmodified
  results.py     game logs to tables, Wilson CIs
configs/         frozen configs, one per model
scripts/         play, run the benchmark, build the results table
external/LLM-WikiRace-Benchmark/   the benchmark (git submodule)
```

Tests: `uv run pytest`. The slow ones need the graph and models, and skip without them.
One of them replays the water bear game and checks every click.

## Credits

- [LLM-WikiRace](https://github.com/JuliuszZiomek/LLM-WikiRace-Benchmark) by Juliusz Ziomek et al.:
  the benchmark, the env and the graph (MIT).
- The graph comes from Wikipedia ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).
- Title encoders: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  and [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5).

Code: MIT, see `LICENSE`.
