import json
from pathlib import Path

import pytest

from wikiagent.results import load_games, summarize, wilson


def _write_game(root: Path, game_id: int, path: list[str], status: str) -> None:
    shortest = ["S", "M", "T"]
    directory = root / "easy" / "engine" / "timestamp_20261029_000000"
    directory.mkdir(parents=True, exist_ok=True)
    lines = [
        {
            "game_id": game_id,
            "game_seed": 0,
            "model_seed": 0,
            "model_name": "engine",
            "start_page": shortest[0],
            "target_page": shortest[-1],
            "initial_best_path": shortest,
            "initial_best_path_length": len(shortest) - 1,
        },
        {"step_number": 0, "current_page": "S", "path": path[:1], "status": "in progress"},
        {"status": status, "fail_message": None, "final_page": path[-1], "path": path},
    ]
    log = directory / f"{game_id}_{game_id + 1}.jsonl"
    log.write_text("\n".join(json.dumps(line) for line in lines) + "\n")


@pytest.fixture
def logs(tmp_path: Path) -> Path:
    _write_game(tmp_path, 0, ["S", "M", "T"], "completed")
    _write_game(tmp_path, 1, ["S", "X", "S", "M", "T"], "completed")
    _write_game(tmp_path, 2, ["S", "X", "S", "X", "S"], "failed")
    _write_game(tmp_path, 3, ["S", "Y", "Z"], "failed")
    return tmp_path


def test_games_are_parsed_with_paper_metrics(logs: Path) -> None:
    games = load_games(logs).sort_values("game_id")
    assert games["split"].tolist() == ["easy"] * 4
    assert games["success"].tolist() == [True, True, False, False]
    assert games["steps"].tolist() == [2, 4, 4, 2]
    assert games["suboptimal"].tolist()[:2] == [0, 2]
    assert games["looped"].tolist() == [False, True, True, False]
    assert games["max_visits"].tolist() == [1, 2, 3, 1]


def test_log_paths_are_stored_relative_to_the_root(logs: Path) -> None:
    files = load_games(logs)["file"].tolist()
    assert all(not Path(file).is_absolute() and file.startswith("easy/") for file in files)


def test_summary_averages_per_split(logs: Path) -> None:
    row = summarize(load_games(logs)).iloc[0]
    assert row["success"] == pytest.approx(50.0)
    assert row["suboptimal"] == pytest.approx(1.0)
    assert row["loop_freq"] == pytest.approx(50.0)
    assert row["recovery"] == pytest.approx(50.0)
    assert row["max_visits"] == pytest.approx(7 / 4)


def test_wilson_interval_matches_known_value() -> None:
    low, high = wilson(20, 100)
    assert low == pytest.approx(0.1333, abs=1e-3)
    assert high == pytest.approx(0.2888, abs=1e-3)
    assert wilson(0, 10)[0] == 0.0


def test_unfinished_game_is_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "easy" / "engine" / "timestamp_x"
    directory.mkdir(parents=True)
    (directory / "1_2.jsonl").write_text(json.dumps({"game_id": 1}) + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        load_games(tmp_path)
