#!/usr/bin/env bash
# One-time setup: Python deps, the Wikipedia graph and the trained models.
#   ./download.sh          everything, all five Rerankers (about 1.5 GB)
#   ./download.sh --lite   only Reranker 3000, the fair titles-only model (about 0.5 GB)
set -euo pipefail
cd "$(dirname "$0")"

MODELS_REPO=bryo-labs/wikirace-reranker
BENCH=external/LLM-WikiRace-Benchmark
HF="uvx --from huggingface_hub hf download"

git submodule update --init

# The graph: from the benchmark authors' own Hugging Face dataset.
if [ ! -f "$BENCH/data/wikidata/wiki_graph_sparse_filtered.npz" ]; then
  $HF juliusz-ziomek/LLM-WikiRace-Benchmark wikidata.zip --repo-type dataset --local-dir "$BENCH/data/"
  unzip -q -o "$BENCH/data/wikidata.zip" -d "$BENCH/data/wikidata/"
  rm -rf "$BENCH/data/wikidata.zip" "$BENCH/data/.cache" "$BENCH/data/wikidata/__MACOSX"
fi

# The models: checkpoints into checkpoints/, title vectors and graph tables into data/cache/.
if [ "${1:-}" = "--lite" ]; then
  $HF "$MODELS_REPO" --local-dir . \
    --include "checkpoints/ranker-a-bge-v2.pt" --include "data/cache/emb_bge-small-en-v1.5.npy"
else
  $HF "$MODELS_REPO" --local-dir . --include "checkpoints/*" --include "data/cache/*"
fi
rm -rf .cache

uv sync
if [ "${1:-}" = "--lite" ]; then
  echo "done: try  uv run python scripts/play.py --model 3000 --start Pizza --target Octopus"
else
  echo "done: try  uv run python scripts/play.py --model 5000 --split hard --game 6"
fi
