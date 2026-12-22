import numpy as np
import pytest

from wikiagent.policies import GreedyPolicy, RerankerPolicy


def _fixed_scores(scores: list[float]):
    return lambda target, candidates: np.array(scores)


def test_reranker_clicks_the_target_when_shown() -> None:
    policy = RerankerPolicy("test", _fixed_scores([5.0, 4.0, 0.0]), visit_penalty=2.0)
    assert policy.choose(0, 9, [0], np.array([1, 2, 9])) == 2


def test_reranker_penalizes_visited_pages() -> None:
    policy = RerankerPolicy("test", _fixed_scores([5.0, 4.0, 0.0]), visit_penalty=2.0)
    assert policy.choose(0, 7, [0], np.array([1, 2, 3])) == 0
    assert policy.choose(0, 7, [0, 1], np.array([1, 2, 3])) == 1


def test_reranker_novelty_penalizes_links_like_recent_pages() -> None:
    title_vectors = np.eye(4, dtype=np.float16)
    title_vectors[1] = title_vectors[0]  # page 1 looks exactly like page 0
    policy = RerankerPolicy(
        "test",
        _fixed_scores([1.0, 0.5]),
        visit_penalty=0.0,
        novelty=1.0,
        title_vectors=title_vectors,
    )
    assert policy.choose(0, 3, [3, 0], np.array([1, 2])) == 1


def test_reranker_novelty_needs_title_vectors() -> None:
    with pytest.raises(ValueError, match="title vectors"):
        RerankerPolicy("test", _fixed_scores([]), visit_penalty=1.0, novelty=1.0)


def test_greedy_avoids_revisits_only_when_asked() -> None:
    title_vectors = np.eye(4, dtype=np.float16)
    title_vectors[1] = title_vectors[3]  # page 1 looks exactly like target 3
    history = [0, 1, 0]
    candidates = np.array([1, 2])
    avoiding = GreedyPolicy(title_vectors, avoid_revisits=True, encoder="toy")
    plain = GreedyPolicy(title_vectors, avoid_revisits=False, encoder="toy")
    assert avoiding.choose(0, 3, history, candidates) == 1
    assert plain.choose(0, 3, history, candidates) == 0
    assert (avoiding.name, plain.name) == ("greedy-toy-la", "greedy-toy")
