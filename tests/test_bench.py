"""Slow tests against the real benchmark. They skip when the graph or models are missing."""

import json
from pathlib import Path

import pytest

from wikiagent.bench import PolicyEngine, load_bench_graph, run_split
from wikiagent.policies import RandomPolicy
from wikiagent.ranker import load_policy
from wikiagent.wikigraph import BENCHMARK_DATA_DIR, CACHE_DIR, REPO_ROOT, load_graph

pytestmark = pytest.mark.skipif(
    not (BENCHMARK_DATA_DIR / "wiki_graph_sparse_filtered.npz").exists(),
    reason="benchmark graph not downloaded",
)


def _games(root: Path) -> list[list[dict]]:
    games = []
    for log in sorted(root.rglob("*.jsonl")):
        lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        for line in lines:
            line.pop("token_usage", None)  # holds timings
        games.append(lines)
    return games


def test_bfs_cache_does_not_change_the_games(tmp_path: Path) -> None:
    title_to_id = load_graph().title_to_id
    for cache_bfs, name in [(True, "cached"), (False, "plain")]:
        engine = PolicyEngine(RandomPolicy(seed=3), title_to_id, seed=3)
        bench_graph = load_bench_graph(cache_bfs=cache_bfs)
        run_split(bench_graph, engine, "easy", 0, tmp_path / name, [0, 1])
    cached, plain = _games(tmp_path / "cached"), _games(tmp_path / "plain")
    assert len(cached) == 2
    assert cached == plain


@pytest.mark.skipif(
    not (CACHE_DIR / "graph_in2_link128.npy").exists(), reason="Reranker 5000 not downloaded"
)
def test_reranker_5000_replays_the_benchmarked_water_bear_game(tmp_path: Path) -> None:
    graph = load_graph()
    policy = load_policy(REPO_ROOT / "configs" / "ranker-d-v2.yaml", graph)
    engine = PolicyEngine(policy, graph.title_to_id, seed=0)
    run_split(load_bench_graph(), engine, "hard", 0, tmp_path, [6])
    (game,) = _games(tmp_path)
    assert game[-1]["path"] == [
        "Airscape", "Tiësto", "France", "Qatar", "Fungus", "Tardigrade", "Heterotardigrada",
        "Echiniscidae", "Bryodelphax",
    ]  # fmt: skip
