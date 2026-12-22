"""The LLM-WikiRace link graph, with pages renumbered 0..n-1.

The benchmark stores links as a CSR matrix indexed by raw Wikipedia page id, which is sparse (ids go
up to about 80M for 549,232 pages). Here every page gets a dense id in raw-id order, so per-page
arrays such as title vectors and link tables are indexed by row.
"""

from __future__ import annotations

import gzip
import json
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = REPO_ROOT / "external" / "LLM-WikiRace-Benchmark"
BENCHMARK_DATA_DIR = BENCHMARK_DIR / "data" / "wikidata"
SPLITS_DIR = BENCHMARK_DIR / "data" / "splits"
CACHE_DIR = REPO_ROOT / "data" / "cache"


class WikiGraph:
    """Links between pages as CSR arrays over dense ids, with each page's raw id and title."""

    def __init__(
        self, indptr: np.ndarray, indices: np.ndarray, raw_ids: np.ndarray, titles: np.ndarray
    ) -> None:
        self.indptr = indptr
        self.indices = indices
        self.raw_ids = raw_ids
        self.titles = titles

    @property
    def n_nodes(self) -> int:
        return len(self.raw_ids)

    @property
    def n_edges(self) -> int:
        return len(self.indices)

    @cached_property
    def title_to_id(self) -> dict[str, int]:
        return {title: page for page, title in enumerate(self.titles)}

    def index_of(self, title: str) -> int:
        """Dense id of the page with this exact title.

        Raises:
            KeyError: no page has this title.
        """
        return self.title_to_id[title]

    def children(self, page: int) -> np.ndarray:
        """Pages this page links to, in ascending id order."""
        return self.indices[self.indptr[page] : self.indptr[page + 1]]

    def out_degree(self) -> np.ndarray:
        return np.diff(self.indptr)

    def in_degree(self) -> np.ndarray:
        return np.bincount(self.indices, minlength=self.n_nodes)

    def save(self, path: Path) -> None:
        titles = "\n".join(self.titles).encode("utf-8")
        np.savez(
            path,
            indptr=self.indptr,
            indices=self.indices,
            raw_ids=self.raw_ids,
            titles=np.frombuffer(titles, dtype=np.uint8),
        )

    @classmethod
    def load(cls, path: Path) -> WikiGraph:
        with np.load(path) as archive:
            titles = archive["titles"].tobytes().decode("utf-8").split("\n")
            return cls(
                archive["indptr"],
                archive["indices"],
                archive["raw_ids"],
                np.array(titles, dtype=object),
            )


def load_raw_graph(data_dir: Path = BENCHMARK_DATA_DIR) -> WikiGraph:
    """Read the benchmark's graph files and renumber pages densely, dropping duplicate links."""
    with np.load(data_dir / "wiki_graph_sparse_filtered.npz") as raw:
        row_ptr, raw_targets = raw["row_ptr"], raw["col_indices"]
    with gzip.open(data_dir / "id_to_title_filtered.json.gz", "rt", encoding="utf-8") as handle:
        id_to_title: dict[str, str] = json.load(handle)

    raw_ids = np.array(sorted(int(key) for key in id_to_title), dtype=np.int64)
    titles = np.array([id_to_title[str(raw_id)] for raw_id in raw_ids], dtype=object)
    if any("\n" in title for title in titles):
        raise ValueError("a title contains a newline: the cache format joins titles with newlines")

    starts, ends = row_ptr[raw_ids], row_ptr[raw_ids + 1]
    lengths = ends - starts
    if lengths.sum() != len(raw_targets):
        raise ValueError("links found on rows without a title")
    # position of every link inside raw_targets, rows taken in raw-id order
    offsets = np.repeat(starts - np.concatenate(([0], np.cumsum(lengths)[:-1])), lengths)
    raw_targets = raw_targets[np.arange(len(raw_targets)) + offsets]

    targets = np.searchsorted(raw_ids, raw_targets)
    if not np.array_equal(raw_ids[np.minimum(targets, len(raw_ids) - 1)], raw_targets):
        raise ValueError("a link points to a page without a title")

    indptr = np.concatenate(([0], np.cumsum(lengths)))
    matrix = csr_matrix(
        (np.ones(len(targets), dtype=np.int8), targets.astype(np.int32), indptr),
        shape=(len(raw_ids), len(raw_ids)),
    )
    matrix.sum_duplicates()  # also sorts each row
    return WikiGraph(
        matrix.indptr.astype(np.int64), matrix.indices.astype(np.int32), raw_ids, titles
    )


def load_graph(cache: Path = CACHE_DIR / "graph_dense.npz") -> WikiGraph:
    """The dense graph, built from the benchmark files on first use and cached."""
    if cache.exists():
        return WikiGraph.load(cache)
    graph = load_raw_graph()
    cache.parent.mkdir(parents=True, exist_ok=True)
    graph.save(cache)
    return graph
