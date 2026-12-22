import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from wikiagent.wikigraph import BENCHMARK_DATA_DIR, WikiGraph, load_raw_graph


def _write_benchmark_files(
    directory: Path, links: dict[int, list[int]], titles: dict[int, str]
) -> Path:
    """A toy graph in the benchmark's file format: CSR rows indexed by raw page id."""
    n_rows = max(*titles, *(page for targets in links.values() for page in targets)) + 1
    row_ptr = [0]
    targets: list[int] = []
    for row in range(n_rows):
        targets.extend(links.get(row, []))
        row_ptr.append(len(targets))
    np.savez(
        directory / "wiki_graph_sparse_filtered.npz",
        row_ptr=np.array(row_ptr, dtype=np.int64),
        col_indices=np.array(targets, dtype=np.int32),
    )
    with gzip.open(directory / "id_to_title_filtered.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({str(raw_id): title for raw_id, title in titles.items()}, handle)
    return directory


@pytest.fixture
def toy(tmp_path: Path) -> WikiGraph:
    titles = {3: "A", 10: "B", 30: "C", 31: "D"}  # sparse raw ids
    links = {3: [10, 30], 10: [30, 30, 3], 30: [31], 31: [3]}  # 10 -> 30 twice
    return load_raw_graph(_write_benchmark_files(tmp_path, links, titles))


def test_pages_are_numbered_in_raw_id_order(toy: WikiGraph) -> None:
    assert toy.n_nodes == 4
    assert toy.raw_ids.tolist() == [3, 10, 30, 31]
    assert toy.titles.tolist() == ["A", "B", "C", "D"]


def test_duplicate_links_are_dropped_and_rows_sorted(toy: WikiGraph) -> None:
    assert toy.n_edges == 6
    assert toy.titles[toy.children(1)].tolist() == ["A", "C"]


def test_degrees_count_links_out_and_in(toy: WikiGraph) -> None:
    assert toy.out_degree().tolist() == [2, 2, 1, 1]
    assert toy.in_degree().tolist() == [2, 1, 2, 1]


def test_unknown_title_raises_key_error(toy: WikiGraph) -> None:
    assert toy.index_of("C") == 2
    with pytest.raises(KeyError):
        toy.index_of("Z")


def test_cache_file_round_trips(toy: WikiGraph, tmp_path: Path) -> None:
    path = tmp_path / "graph.npz"
    toy.save(path)
    loaded = WikiGraph.load(path)
    assert np.array_equal(loaded.indptr, toy.indptr)
    assert np.array_equal(loaded.indices, toy.indices)
    assert np.array_equal(loaded.raw_ids, toy.raw_ids)
    assert loaded.titles.tolist() == toy.titles.tolist()


@pytest.mark.skipif(
    not (BENCHMARK_DATA_DIR / "wiki_graph_sparse_filtered.npz").exists(),
    reason="benchmark graph not downloaded",
)
def test_real_graph_has_the_benchmarks_links() -> None:
    graph = load_raw_graph(BENCHMARK_DATA_DIR)
    assert graph.n_nodes == 549_232
    raw = np.load(BENCHMARK_DATA_DIR / "wiki_graph_sparse_filtered.npz")
    row_ptr, targets = raw["row_ptr"], raw["col_indices"]
    for page in np.random.default_rng(0).choice(graph.n_nodes, size=200, replace=False):
        raw_id = graph.raw_ids[page]
        expected = np.unique(targets[row_ptr[raw_id] : row_ptr[raw_id + 1]])
        assert np.array_equal(graph.raw_ids[graph.children(page)], expected)
