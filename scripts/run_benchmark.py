"""Play the official LLM-WikiRace splits with one player. Logs go to results/raw/bench/.

uv run python scripts/run_benchmark.py --policy ranker --config configs/ranker-d-v2.yaml
uv run python scripts/run_benchmark.py --policy greedy-la --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np

from wikiagent.bench import PolicyEngine, load_bench_graph, run_split
from wikiagent.policies import GreedyPolicy, Policy, RandomPolicy
from wikiagent.ranker import TITLE_VECTOR_FILES, load_policy
from wikiagent.results import SPLITS
from wikiagent.wikigraph import CACHE_DIR, REPO_ROOT, WikiGraph, load_graph

OUT_DIR = REPO_ROOT / "results" / "raw" / "bench"


def make_policy(args: argparse.Namespace, graph: WikiGraph, seed: int) -> Policy:
    """The player the command line asks for."""
    if args.policy == "random":
        return RandomPolicy(seed=seed)
    if args.policy == "ranker":
        return load_policy(args.config, graph)
    title_vectors = np.load(CACHE_DIR / TITLE_VECTOR_FILES[args.emb])
    return GreedyPolicy(title_vectors, avoid_revisits=args.policy == "greedy-la", encoder=args.emb)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--policy", required=True, choices=["random", "greedy", "greedy-la", "ranker"]
    )
    parser.add_argument("--config", type=Path, help="frozen config, for --policy ranker")
    parser.add_argument(
        "--emb", default="minilm", choices=list(TITLE_VECTOR_FILES), help="for greedy"
    )
    parser.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    if args.policy == "ranker" and args.config is None:
        parser.error("--policy ranker needs --config")

    graph = load_graph()
    bench_graph = load_bench_graph()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        policy = make_policy(args, graph, seed)
        engine = PolicyEngine(policy, graph.title_to_id, seed=seed)
        for split in args.splits:
            started = time.monotonic()
            # the benchmark client prints a line per click: keep it out of the terminal
            with (
                open(OUT_DIR.parent / f"bench_{policy.name}.stdout", "a") as log,
                contextlib.redirect_stdout(log),
            ):
                run_split(bench_graph, engine, split, seed, OUT_DIR)
            print(
                f"{policy.name} seed {seed} {split}: {time.monotonic() - started:.0f} s", flush=True
            )


if __name__ == "__main__":
    main()
