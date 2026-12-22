"""Benchmark game logs to a per-game table and a per (engine, split) summary in the paper's metrics.

The benchmark logger writes <root>/<split>/<engine>/timestamp_<time>/<start>_<target>.jsonl: the
first line describes the game, the last line is the result, the lines between are the clicks.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

SPLITS = ["easy", "medium", "hard"]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a success rate, 95% by default."""
    if n == 0:
        return 0.0, 0.0
    rate = successes / n
    denominator = 1 + z**2 / n
    centre = (rate + z**2 / (2 * n)) / denominator
    half_width = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def parse_game(path: Path, root: Path) -> dict[str, Any]:
    """One game log as a table row. `file` is relative to `root`.

    Raises:
        ValueError: the game never finished.
    """
    lines = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(lines) < 2 or "final_page" not in lines[-1]:
        raise ValueError(f"incomplete game log: {path}")
    info, result = lines[0], lines[-1]
    pages = result["path"]
    clicks = len(pages) - 1
    shortest = info["initial_best_path_length"]
    success = result["status"] == "completed"
    visits = Counter(pages)
    return {
        "split": path.parts[-4],
        "engine": info["model_name"],
        "game_seed": info["game_seed"],
        "model_seed": info["model_seed"],
        "game_id": info["game_id"],
        "start": info["start_page"],
        "target": info["target_page"],
        "best_len": shortest,
        "status": result["status"],
        "success": success,
        "steps": clicks,
        "suboptimal": clicks - shortest if success else None,
        "looped": max(visits.values()) > 1,
        "max_visits": max(visits.values()),
        "path": pages,
        "fail_message": result.get("fail_message"),
        "file": str(path.relative_to(root)),
    }


def load_games(*roots: Path) -> pd.DataFrame:
    """Every game log under the roots, one row per game."""
    rows = [
        parse_game(path, Path(root))
        for root in roots
        for path in sorted(Path(root).rglob("*.jsonl"))
    ]
    return pd.DataFrame(rows)


def summarize(games: pd.DataFrame) -> pd.DataFrame:
    """One row per (engine, split).

    Success is the mean over seeds. The Wilson CI uses n = games per seed: every seed replays the
    same games, so pooling seeds would overstate the certainty.
    """
    rows = []
    for (engine, split), group in games.groupby(["engine", "split"], sort=False):
        per_seed = group.groupby("game_seed")["success"].mean()
        n_games = int(group.groupby("game_seed").size().max())
        mean = float(per_seed.mean())
        low, high = wilson(round(mean * n_games), n_games)
        looped = group[group["looped"]]
        rows.append(
            {
                "engine": engine,
                "split": split,
                "games": n_games,
                "seeds": len(per_seed),
                "success": 100 * mean,
                "ci_lo": 100 * low,
                "ci_hi": 100 * high,
                "seed_min": 100 * float(per_seed.min()),
                "seed_max": 100 * float(per_seed.max()),
                "suboptimal": group.loc[group["success"], "suboptimal"].mean(),
                "loop_freq": 100 * group["looped"].mean(),
                "recovery": 100 * looped["success"].mean() if len(looped) else float("nan"),
                "max_visits": group["max_visits"].mean(),
                "steps": group["steps"].mean(),
            }
        )
    summary = pd.DataFrame(rows)
    present = set(summary["split"])
    order = [split for split in SPLITS if split in present] + sorted(present - set(SPLITS))
    summary["split"] = pd.Categorical(summary["split"], order)
    return summary.sort_values(["engine", "split"]).reset_index(drop=True)


def markdown(summary: pd.DataFrame) -> str:
    """One row per engine: success with CI per split, extra clicks, and loop stats on hard."""
    header = ["Engine", "Easy", "Medium", "Hard", "Extra clicks E/M/H", "Loop freq hard %",
              "Recovery hard %"]  # fmt: skip
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for engine, group in summary.groupby("engine", sort=False):
        by_split = {row["split"]: row for _, row in group.iterrows()}
        easy, medium, hard = (by_split.get(split) for split in SPLITS)
        extra = "/".join(_number(row, "suboptimal", ".1f") for row in (easy, medium, hard))
        lines.append(
            f"| {engine} | {_success(easy)} | {_success(medium)} | {_success(hard)} | {extra} | "
            f"{_number(hard, 'loop_freq', '.0f')} | {_number(hard, 'recovery', '.0f')} |"
        )
    return "\n".join(lines)


def _success(row: pd.Series | None) -> str:
    if row is None:
        return "-"
    return f"{row['success']:.1f} ({row['ci_lo']:.0f} to {row['ci_hi']:.0f})"


def _number(row: pd.Series | None, column: str, spec: str) -> str:
    return "-" if row is None or pd.isna(row[column]) else format(row[column], spec)
