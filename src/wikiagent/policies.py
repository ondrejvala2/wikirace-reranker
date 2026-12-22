"""Players that pick the next link from what the game shows: page ids, never distances.

A page id is only a row index into per-page arrays (title vectors, link tables), so a policy knows
no more than the titles and the tables built from them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Protocol

import numpy as np

Scorer = Callable[[int, np.ndarray], np.ndarray]


class Policy(Protocol):
    """Picks one of the links shown on the current page."""

    name: str

    def choose(self, current: int, target: int, history: list[int], candidates: np.ndarray) -> int:
        """Return an index into `candidates`. `history` is every visited page, current last."""
        ...


class RandomPolicy:
    """Clicks a random link."""

    def __init__(self, seed: int = 0) -> None:
        self.name = "random"
        self._rng = np.random.default_rng(seed)

    def choose(self, current: int, target: int, history: list[int], candidates: np.ndarray) -> int:
        return int(self._rng.integers(len(candidates)))


class GreedyPolicy:
    """Clicks the link whose title vector is closest to the target's (cosine).

    With avoid_revisits it never clicks a visited page while an unvisited one is shown.
    """

    def __init__(self, title_vectors: np.ndarray, *, avoid_revisits: bool, encoder: str) -> None:
        self.name = f"greedy-{encoder}" + ("-la" if avoid_revisits else "")
        self._title_vectors = title_vectors
        self._avoid_revisits = avoid_revisits

    def choose(self, current: int, target: int, history: list[int], candidates: np.ndarray) -> int:
        vectors = self._title_vectors
        scores = vectors[candidates].astype(np.float32) @ vectors[target].astype(np.float32)
        if self._avoid_revisits:
            visited = np.isin(candidates, history)
            if not visited.all():
                scores[visited] = -np.inf
        return int(np.argmax(scores))


class RerankerPolicy:
    """Clicks the best-scored link, after penalties for revisits and for drifting sideways.

    Always clicks the target when it is shown. The visit penalty subtracts visit_penalty per earlier
    visit of a link. The novelty penalty subtracts novelty times the link's best title similarity to
    the last `window` visited pages, which breaks long walks through one cluster of similar pages.
    """

    def __init__(
        self,
        name: str,
        scorer: Scorer,
        *,
        visit_penalty: float,
        novelty: float = 0.0,
        title_vectors: np.ndarray | None = None,
        window: int = 4,
    ) -> None:
        if novelty and title_vectors is None:
            raise ValueError("the novelty penalty needs title vectors")
        self.name = name
        self._scorer = scorer
        self._visit_penalty = visit_penalty
        self._novelty = novelty
        self._title_vectors = title_vectors
        self._window = window

    def choose(self, current: int, target: int, history: list[int], candidates: np.ndarray) -> int:
        shown = np.flatnonzero(candidates == target)
        if len(shown):
            return int(shown[0])
        scores = np.asarray(self._scorer(target, candidates), dtype=np.float32)
        visits = Counter(history)
        # not in place: the int64 visit counts promote scores to float64, which keeps argmax ties
        # exactly as benchmarked
        scores = scores - self._visit_penalty * np.array([visits[int(page)] for page in candidates])
        if self._novelty and len(history) > 1:
            scores = scores - self._novelty * self._similarity_to_recent(history, candidates)
        return int(np.argmax(scores))

    def _similarity_to_recent(self, history: list[int], candidates: np.ndarray) -> np.ndarray:
        vectors = self._title_vectors
        recent = vectors[history[-self._window :]].astype(np.float32)
        return (vectors[candidates].astype(np.float32) @ recent.T).max(axis=1)
