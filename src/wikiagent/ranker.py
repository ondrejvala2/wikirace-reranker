"""The Reranker: a small network that scores each shown link for how close it leads to the target.

It reads frozen title vectors of the link and the target. The graph-aware models (Reranker 4000 and
5000) also read per-page tables memorized from this graph: link counts and link vectors, which say
where a page links to and what links to it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from wikiagent.policies import RerankerPolicy
from wikiagent.wikigraph import CACHE_DIR, REPO_ROOT, WikiGraph, load_graph

TITLE_VECTOR_FILES = {"minilm": "emb_all-MiniLM-L6-v2.npy", "bge": "emb_bge-small-en-v1.5.npy"}
# Frozen configs also record how each model was trained. Playing needs none of these.
TRAINING_KEYS = frozenset(
    {"beta", "lr", "weight_decay", "batch", "epochs", "seed", "frozen", "data_tag", "init",
     "near_weight"}
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class RankerConfig:
    """What a trained Reranker reads and how it plays, as frozen before its benchmark run.

    Attributes:
        emb: title encoder, a key of TITLE_VECTOR_FILES.
        degree: add link counts of the link and the target.
        graph: add link counts and the link vectors graph_{out,in}_<graph_emb>.npy.
        hop2: add graph_in2_<graph_emb>.npy: who links to the pages that link to the target.
        lam: visit penalty.
        novelty: penalty for links whose titles look like the last pages visited.
    """

    name: str
    checkpoint: str
    checkpoint_sha256: str
    emb: str = "minilm"
    degree: bool = False
    graph: bool = False
    graph_emb: str = "k64"
    hop2: bool = False
    hidden: int = 256
    dropout: float = 0.1
    lam: float = 1.0
    novelty: float = 0.0

    @property
    def uses_link_counts(self) -> bool:
        return self.degree or self.graph


def load_config(path: Path) -> RankerConfig:
    """Read a frozen config.

    Raises:
        ValueError: the file is not a config this code can play.
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: not a mapping")
    known = {field.name for field in fields(RankerConfig)}
    unknown = set(raw) - known - TRAINING_KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    missing = {"name", "checkpoint", "checkpoint_sha256"} - set(raw)
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    if raw.get("hop2") and not raw.get("graph"):
        raise ValueError(f"{path}: hop2 needs graph")
    return RankerConfig(**{key: value for key, value in raw.items() if key in known})


class Ranker(nn.Module):
    """Two towers project the link's and the target's title vectors. A pair network scores
    [link, target, link * target, |link - target|, dot product of the title vectors, extra]."""

    def __init__(
        self, dim: int, hidden: int, n_extra: int, dropout: float, proj: int = 128
    ) -> None:
        super().__init__()

        def tower() -> nn.Sequential:
            return nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, proj))

        # attribute names are the checkpoints' state_dict keys
        self.tower_c = tower()
        self.tower_t = tower()
        self.pair = nn.Sequential(
            nn.Linear(4 * proj + 1 + n_extra, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self, links: torch.Tensor, target: torch.Tensor, extra: torch.Tensor | None
    ) -> torch.Tensor:
        """links [B, K, D], target [B, D], extra [B, K, E] or None -> scores [B, K]."""
        projected_links = self.tower_c(links)
        projected_target = self.tower_t(target)[:, None, :].expand_as(projected_links)
        cosine = (links * target[:, None, :]).sum(-1, keepdim=True)
        parts = [
            projected_links,
            projected_target,
            projected_links * projected_target,
            (projected_links - projected_target).abs(),
            cosine,
        ]
        if extra is not None:
            parts.append(extra)
        return self.pair(torch.cat(parts, dim=-1)).squeeze(-1)


class Features:
    """Turns page ids into the Ranker's inputs: title vectors plus the config's extra features."""

    def __init__(self, config: RankerConfig, graph: WikiGraph | None = None) -> None:
        self.title_vectors = _table(TITLE_VECTOR_FILES[config.emb])
        self._link_counts = config.uses_link_counts
        self._graph = config.graph
        self._hop2 = config.hop2
        if self._link_counts:
            graph = graph or load_graph()
            self._log_in = _log_count(graph.in_degree())
            self._log_out = _log_count(graph.out_degree())
        if self._graph:
            self._links_out = _table(f"graph_out_{config.graph_emb}.npy")
            self._links_in = _table(f"graph_in_{config.graph_emb}.npy")
        if self._hop2:
            self._links_in2 = _table(f"graph_in2_{config.graph_emb}.npy")

    @property
    def n_extra(self) -> int:
        width = self._links_out.shape[1] if self._graph else 0
        return 3 * self._link_counts + (3 * width + 1) * self._graph + (width + 1) * self._hop2

    def __call__(
        self, target: torch.Tensor, links: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """target [B], links [B, K] page ids -> (links, target, extra), in Ranker.forward order."""
        parts = []
        if self._link_counts:
            target_in = self._log_in[target][:, None].expand_as(links)
            parts.append(torch.stack([self._log_in[links], self._log_out[links], target_in], -1))
        if self._graph:
            link_out = self._links_out[links].float()  # where the link leads
            link_in = self._links_in[links].float()  # what links to the link
            target_in = self._links_in[target].float()[:, None, :].expand_as(link_out)
            leads_in = link_out * target_in
            parts += [link_out, leads_in, link_in * target_in, leads_in.sum(-1, keepdim=True)]
            if self._hop2:
                target_in2 = self._links_in2[target].float()[:, None, :].expand_as(link_out)
                leads_in2 = link_out * target_in2
                parts += [leads_in2, leads_in2.sum(-1, keepdim=True)]
        extra = torch.cat(parts, dim=-1) if parts else None
        return self.title_vectors[links].float(), self.title_vectors[target].float(), extra


class TorchScorer:
    """Scores the shown links of one game state with a trained Ranker."""

    def __init__(self, model: Ranker, features: Features) -> None:
        self._model = model.eval()
        self._features = features

    @torch.no_grad()
    def __call__(self, target: int, candidates: np.ndarray) -> np.ndarray:
        target_ids = torch.tensor([target])
        link_ids = torch.from_numpy(np.asarray(candidates, dtype=np.int64))[None]
        return self._model(*self._features(target_ids, link_ids))[0].numpy()


def load_policy(config_path: Path, graph: WikiGraph | None = None) -> RerankerPolicy:
    """The player a frozen config describes, with its checkpoint verified against the config.

    Sets torch to one thread for the whole process: one click scores at most 50 links, so more
    threads only add overhead.

    Raises:
        ValueError: the checkpoint is not the one the config was frozen with.
    """
    config = load_config(config_path)
    features = Features(config, graph)
    model = Ranker(features.title_vectors.shape[1], config.hidden, features.n_extra, config.dropout)
    checkpoint = REPO_ROOT / config.checkpoint
    if _sha256(checkpoint) != config.checkpoint_sha256:
        raise ValueError(f"{checkpoint} is not the checkpoint {config_path} was frozen with")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    torch.set_num_threads(1)
    return RerankerPolicy(
        config.name,
        TorchScorer(model, features),
        visit_penalty=config.lam,
        novelty=config.novelty,
        title_vectors=features.title_vectors.numpy() if config.novelty else None,
    )


def _table(file_name: str) -> torch.Tensor:
    return torch.from_numpy(np.load(CACHE_DIR / file_name))


def _log_count(counts: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.log1p(counts).astype(np.float32) / 10)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
