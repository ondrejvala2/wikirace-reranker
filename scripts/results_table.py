"""Summarize benchmark game logs into a markdown table and two CSVs.

uv run python scripts/results_table.py                     # results/raw/bench -> results/
uv run python scripts/results_table.py LOG_ROOT --out results/bench
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from wikiagent.results import load_games, markdown, summarize
from wikiagent.wikigraph import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "roots", nargs="*", type=Path, default=[REPO_ROOT / "results" / "raw" / "bench"]
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "results" / "bench", help="file prefix"
    )
    args = parser.parse_args()

    games = load_games(*args.roots)
    if games.empty:
        sys.exit(f"no game logs under {', '.join(map(str, args.roots))}")
    summary = summarize(games)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(f"{args.out}_summary.csv", index=False, float_format="%.2f")
    games.drop(columns=["path"]).to_csv(f"{args.out}_games.csv", index=False)
    table = markdown(summary)
    Path(f"{args.out}.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
