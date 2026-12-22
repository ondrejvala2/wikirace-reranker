"""Plays a Policy in the official benchmark env, unmodified, through its own client and logger.

The one speed-up: the env's BFS from the target is cached for the current target. Games run one at
a time, so a single-entry cache returns exactly what the env would compute.
"""

from __future__ import annotations

import datetime
import time
from pathlib import Path
from typing import Any

import numpy as np
from LLM_wikirace.config import DATA_DIR
from LLM_wikirace.data_utils import WikiGraph as BenchGraph
from LLM_wikirace.data_utils import load_test_pages, load_wikigraph
from LLM_wikirace.game_engine import GameState, WikiRaceEngine
from LLM_wikirace.llm_inference_engine import LLMInferenceEngine
from LLM_wikirace.llm_playable_cli_local import BatchLocalLLMClient
from LLM_wikirace.logger import Logger
from LLM_wikirace.wikirace_env import get_possible_game_ids

from wikiagent.policies import Policy

MAX_CHOICES = 50
MAX_CLICKS = 30


class PolicyEngine(LLMInferenceEngine):
    """Plugs a Policy into the benchmark in place of an LLM. It sees titles only, as an LLM does."""

    def __init__(self, policy: Policy, title_to_id: dict[str, int], seed: int) -> None:
        super().__init__(model_name=policy.name, model_seed=seed)
        self.policy = policy
        self._title_to_id = title_to_id

    def batch_ask_for_choice(
        self, game_states: list[GameState]
    ) -> tuple[list[int], list[str], list[dict[str, float]], list[GameState]]:
        """The benchmark's engine interface: one choice per game state, with timing as usage."""
        choices, answers, usages = [], [], []
        for state in game_states:
            started = time.perf_counter()
            choice = self._choose(state)
            choices.append(choice)
            answers.append(state.available_choices[choice])
            usages.append({"inference_time": time.perf_counter() - started})
        return choices, answers, usages, game_states

    def _choose(self, state: GameState) -> int:
        ids = self._title_to_id
        candidates = np.array([ids[title] for title in state.available_choices], dtype=np.int64)
        history = [ids[title] for title in state.history]
        choice = self.policy.choose(
            ids[state.current_page], ids[state.target_page], history, candidates
        )
        if not 0 <= choice < len(candidates):
            raise IndexError(f"{self.policy.name} chose link {choice} of {len(candidates)}")
        return choice


def load_bench_graph(*, cache_bfs: bool = True) -> BenchGraph:
    """The benchmark's own graph object, optionally with its BFS cached per target."""
    graph = load_wikigraph()
    if cache_bfs:
        _cache_last_bfs(graph)
    return graph


def run_split(
    graph: BenchGraph,
    engine: PolicyEngine,
    split: str,
    game_seed: int,
    out_dir: Path,
    game_ids: list[int] | None = None,
) -> None:
    """Play a benchmark split (or some of its games), as the benchmark's own evaluator does."""
    pages_csv = Path(DATA_DIR) / "splits" / f"{split}.csv"
    ids = game_ids if game_ids is not None else get_possible_game_ids(split)
    run_games(graph, engine, pages_csv, game_seed, out_dir, ids)


def run_games(
    graph: BenchGraph,
    engine: PolicyEngine,
    pages_csv: Path,
    game_seed: int,
    out_dir: Path,
    game_ids: list[int],
) -> None:
    """Play rows `game_ids` of a start,target CSV of raw page ids.

    Logs go to out_dir/<csv name>/<engine name>/, one JSONL file per game.
    """
    game_engine = WikiRaceEngine(
        graph, max_choices=MAX_CHOICES, max_path_length=MAX_CLICKS, game_seed=game_seed
    )
    pages = load_test_pages(str(pages_csv))
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + f"_seed{game_seed}"
    games = [
        {
            "start_timestamp": timestamp,
            "inference_engine_name": engine.name,
            "current_page": pages[game_id][0],
            "target_page": pages[game_id][1],
            "game_id": game_id,
        }
        for game_id in game_ids
    ]
    client = BatchLocalLLMClient(game_engine=game_engine, inference_engine=engine, batch_size=1)
    logger = Logger(
        game_engine=game_engine,
        inference_engine=engine,
        data_path=str(pages_csv),
        save_path=str(out_dir),
    )
    client.run(game_kwargs_list=games, logger=logger)


def _cache_last_bfs(graph: BenchGraph) -> None:
    compute = graph.get_shortest_path_arrays
    cache: dict[tuple[int, int | None], Any] = {}

    def cached(node1: int, node2: int | None = None) -> Any:
        key = (node1, node2)
        if key not in cache:
            cache.clear()
            cache[key] = compute(node1, node2)
        return cache[key]

    graph.get_shortest_path_arrays = cached
