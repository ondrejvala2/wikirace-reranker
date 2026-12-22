"""Play one Wikipedia game with a Reranker, and race an LLM or yourself on the same game.

    uv run python scripts/play.py --model 5000 --split hard --game 6
    uv run python scripts/play.py --model 3000 --start "Pizza" --target "Octopus"
    uv run python scripts/play.py --model 5000 --split hard --game 6 --vs gpt-5
    uv run python scripts/play.py --model 5000 --split hard --game 6 --vs-me

Every player gets the same game in the benchmark's own, unmodified env: titles only, a capped
number of links shown per page and of clicks. --vs runs the benchmark's own LLM runner
(main_LLM.py) with OPENAI_API_KEY and OPENAI_BASE_URL from .env, so any OpenAI-compatible API
works. An LLM game makes one paid API call per click.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from wikiagent.bench import MAX_CLICKS, PolicyEngine, load_bench_graph, run_games
from wikiagent.ranker import load_policy
from wikiagent.results import SPLITS
from wikiagent.wikigraph import BENCHMARK_DIR, REPO_ROOT, SPLITS_DIR, WikiGraph, load_graph

PLAY_DIR = REPO_ROOT / "data" / "play"
MODELS = {
    "1000": "ranker-a-v1",
    "2000": "ranker-a-v2",
    "3000": "ranker-a-bge-v2",
    "4000": "ranker-c-v4-short",
    "5000": "ranker-d-v2",
}


class PlayError(Exception):
    """A game cannot be set up or played; the message says why."""


@dataclass(frozen=True, slots=True)
class GameResult:
    """How one player did, read from the benchmark's game log."""

    reached: bool
    path: list[str]
    shortest: int

    @property
    def clicks(self) -> int:
        return len(self.path) - 1


def write_game(graph: WikiGraph, args: argparse.Namespace) -> Path:
    """Write the chosen game as the benchmark reads games: a start,target CSV of raw page ids."""
    if args.split is not None:
        number = args.game or 0
        with (SPLITS_DIR / f"{args.split}.csv").open() as handle:
            rows = list(csv.reader(handle))
        if not 0 <= number < len(rows) - 1:
            raise PlayError(f"{args.split} has games 0 to {len(rows) - 2}")
        start, target = (int(page) for page in rows[1 + number])
        name = f"{args.split}_{number:03d}"
    else:
        start = int(graph.raw_ids[_page(graph, args.start)])
        target = int(graph.raw_ids[_page(graph, args.target)])
        name = f"custom_{start}_{target}"
    path = PLAY_DIR / name / "game.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows([["0", "1"], [start, target]])
    return path


def play_reranker(graph: WikiGraph, model: str, game: Path, seed: int) -> GameResult:
    """Play the game with a Reranker in the benchmark env."""
    policy = load_policy(REPO_ROOT / "configs" / f"{MODELS[model]}.yaml", graph)
    engine = PolicyEngine(policy, graph.title_to_id, seed=seed)
    logs = game.parent / "reranker"
    before = _logs(logs)
    with contextlib.redirect_stdout(io.StringIO()):  # the env prints a line per click
        run_games(load_bench_graph(), engine, game, seed, logs, [0])
    return _new_result(logs, before)


def play_llm(model: str, game: Path, seed: int) -> GameResult:
    """Run the benchmark's own LLM runner. The key reaches it through a pipe, never a file."""
    env = _read_env()
    key = env.get("OPENAI_API_KEY", "")
    if not key:
        raise PlayError("OPENAI_API_KEY is empty in .env")
    logs = game.parent / "llm"
    logs.mkdir(exist_ok=True)
    before = _logs(logs)
    read_end, write_end = os.pipe()
    os.write(write_end, key.encode())
    os.close(write_end)
    command = [
        sys.executable, str(BENCHMARK_DIR / "main_LLM.py"),
        "--data_path", str(game), "--model", model,
        "--model_seed", str(seed), "--game_seed", str(seed), "--num_workers", "1",
        "--key_file", f"/dev/fd/{read_end}",
    ]  # fmt: skip
    if env.get("OPENAI_BASE_URL"):
        command += ["--provider_url", env["OPENAI_BASE_URL"]]
    try:
        subprocess.run(
            command, cwd=logs, check=True, pass_fds=(read_end,), stdout=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError as error:
        raise PlayError(f"{model} failed to play (exit code {error.returncode})") from error
    finally:
        os.close(read_end)
    return _new_result(logs, before)


def play_human(game: Path, seed: int) -> None:
    """The benchmark's own human CLI, on the same links in the same order. It prints its result."""
    command = [
        sys.executable, str(BENCHMARK_DIR / "main_human.py"),
        "--data_path", str(game), "--game_id", "0", "--game_seed", str(seed),
    ]  # fmt: skip
    try:
        subprocess.run(command, cwd=game.parent, check=True)
    except subprocess.CalledProcessError as error:
        raise PlayError(f"the human game ended with exit code {error.returncode}") from error


def report(player: str, result: GameResult) -> None:
    """Print a player's result and route."""
    outcome = "reached the target" if result.reached else "did not make it"
    print(f"\n{player}: {outcome} in {result.clicks} clicks (shortest route: {result.shortest})")
    print("  " + " -> ".join(result.path))


def _page(graph: WikiGraph, title: str) -> int:
    try:
        return graph.index_of(title)
    except KeyError:
        raise PlayError(f"no page titled {title!r} (titles are case sensitive)") from None


def _logs(root: Path) -> set[Path]:
    return set(root.rglob("*.jsonl")) if root.exists() else set()


def _new_result(root: Path, before: set[Path]) -> GameResult:
    new = _logs(root) - before
    if len(new) != 1:
        raise PlayError(f"expected one new game log under {root}, found {len(new)}")
    text = new.pop().read_text(encoding="utf-8")
    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    if len(lines) < 2 or "final_page" not in lines[-1]:
        raise PlayError(f"the game log under {root} is incomplete")
    info, result = lines[0], lines[-1]
    return GameResult(
        reached=result["status"] == "completed",
        path=result["path"],
        shortest=info["initial_best_path_length"],
    )


def _read_env() -> dict[str, str]:
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        raise PlayError("no .env: copy .env.example to .env and set OPENAI_API_KEY")
    env = {}
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            name, value = line.split("=", 1)
            env[name.strip()] = value.strip().strip("\"'")
    return env


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--model", default="5000", choices=list(MODELS), help="which Reranker")
    game = parser.add_mutually_exclusive_group(required=True)
    game.add_argument("--split", choices=SPLITS, help="play a benchmark game")
    game.add_argument("--start", help="start page title, with --target")
    parser.add_argument("--game", type=int, help="game number in --split (default 0)")
    parser.add_argument("--target", help="target page title, with --start")
    parser.add_argument("--vs", metavar="LLM", help="also let this LLM play, e.g. gpt-5")
    parser.add_argument("--vs-me", action="store_true", help="play it yourself first")
    parser.add_argument("--seed", type=int, default=0, help="link order, the same for everyone")
    args = parser.parse_args()
    if (args.start is None) != (args.target is None):
        parser.error("--start and --target go together")
    if args.start is not None and args.game is not None:
        parser.error("--game picks a game in --split, not with --start")

    try:
        graph = load_graph()
        game_path = write_game(graph, args)
        print(f"game {game_path.parent.name}")
        if args.vs_me:
            play_human(game_path, args.seed)
        results = {f"Reranker {args.model}": play_reranker(graph, args.model, game_path, args.seed)}
        if args.vs:
            print(f"{args.vs} is playing (up to {MAX_CLICKS} API calls)...")
            results[args.vs] = play_llm(args.vs, game_path, args.seed)
    except PlayError as error:
        sys.exit(f"error: {error}")
    for player, result in results.items():
        report(player, result)


if __name__ == "__main__":
    main()
