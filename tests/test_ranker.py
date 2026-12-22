from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import wikiagent.ranker as ranker
from wikiagent.ranker import Features, Ranker, RankerConfig, load_config
from wikiagent.wikigraph import WikiGraph

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _square_graph() -> WikiGraph:
    links = {0: [1], 1: [0, 2], 2: [2, 3], 3: [0]}
    indptr = np.cumsum([0] + [len(links[page]) for page in range(4)])
    indices = np.concatenate([links[page] for page in range(4)]).astype(np.int32)
    return WikiGraph(indptr, indices, np.arange(4), np.array(list("ABCD"), dtype=object))


@pytest.mark.parametrize("config", sorted(CONFIGS.glob("*.yaml")), ids=lambda path: path.stem)
def test_every_shipped_config_loads(config: Path) -> None:
    assert load_config(config).name == config.stem


def test_config_with_an_unknown_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump({"name": "x", "checkpoint": "c.pt", "checkpoint_sha256": "0", "lr": 1.0,
                        "typo": 1})
    )  # fmt: skip
    with pytest.raises(ValueError, match="typo"):
        load_config(path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({"name": "x", "checkpoint": "c.pt"}, "missing keys"),
        (
            {"name": "x", "checkpoint": "c.pt", "checkpoint_sha256": "0", "hop2": True},
            "needs graph",
        ),
        (["not", "a", "mapping"], "not a mapping"),
    ],
)
def test_config_that_cannot_be_played_is_rejected(
    tmp_path: Path, content: object, message: str
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_ranker_scores_every_link() -> None:
    model = Ranker(dim=4, hidden=8, n_extra=2, dropout=0.0)
    scores = model(torch.randn(3, 5, 4), torch.randn(3, 4), torch.randn(3, 5, 2))
    assert scores.shape == (3, 5)


def test_link_memory_features_end_with_the_two_hop_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    monkeypatch.setattr(ranker, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(ranker.TITLE_VECTOR_FILES, "toy", "emb_toy.npy")
    np.save(tmp_path / "emb_toy.npy", rng.normal(size=(4, 8)).astype(np.float16))
    tables = {name: rng.normal(size=(4, 3)).astype(np.float16) for name in ("out", "in", "in2")}
    for name, table in tables.items():
        np.save(tmp_path / f"graph_{name}_t.npy", table)
    config = RankerConfig(
        name="x", checkpoint="", checkpoint_sha256="", emb="toy", graph=True, graph_emb="t",
        hop2=True,
    )  # fmt: skip
    features = Features(config, _square_graph())
    assert features.n_extra == 3 + (3 * 3 + 1) + (3 + 1)

    _, _, extra = features(torch.tensor([3]), torch.tensor([[1, 2]]))

    assert extra.shape == (1, 2, features.n_extra)
    expected = tables["out"][[1, 2]].astype(np.float32) @ tables["in2"][3].astype(np.float32)
    assert np.allclose(extra[0, :, -1].numpy(), expected, atol=1e-3)


def test_checkpoint_that_does_not_match_its_config_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ranker, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(ranker, "REPO_ROOT", tmp_path)
    monkeypatch.setitem(ranker.TITLE_VECTOR_FILES, "toy", "emb_toy.npy")
    np.save(tmp_path / "emb_toy.npy", np.zeros((4, 8), dtype=np.float16))
    (tmp_path / "model.pt").write_bytes(b"not the frozen checkpoint")
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump({"name": "x", "checkpoint": "model.pt", "checkpoint_sha256": "0" * 64,
                        "emb": "toy"})
    )  # fmt: skip
    with pytest.raises(ValueError, match="frozen with"):
        ranker.load_policy(config)
