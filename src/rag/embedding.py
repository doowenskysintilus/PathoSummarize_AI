from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

try:
    from ..utils.config import Config
except ImportError:
    from utils.config import Config

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int
    chunk_overlap: int


class EmbeddingService:
    """Sentence-transformer based embedding service for RAG."""

    def __init__(
        self,
        cfg: Config | DictConfig,
        model_name: str | None = None,
        normalize_embeddings: bool | None = None,
        device: str | None = None,
    ) -> None:
        self.cfg = cfg

        rag_cfg = self._cfg_select("rag", {})
        if isinstance(rag_cfg, DictConfig):
            rag_cfg = OmegaConf.to_container(rag_cfg, resolve=True)
        embeddings_cfg = rag_cfg.get("embeddings", {}) if isinstance(rag_cfg, dict) else {}

        self.model_name = (
            model_name
            or str(embeddings_cfg.get("model_name", "")).strip()
            or "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.normalize_embeddings = (
            bool(normalize_embeddings)
            if normalize_embeddings is not None
            else bool(embeddings_cfg.get("normalize_embeddings", True))
        )

        self.device = device or str(embeddings_cfg.get("device", "")).strip() or None
        self.batch_size = int(embeddings_cfg.get("batch_size", 32))

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for embedding generation. "
                "Install with: pip install sentence-transformers"
            ) from exc

        LOGGER.info("Loading embedding model: %s", self.model_name)
        self.model = SentenceTransformer(self.model_name, device=self.device)

    def _cfg_select(self, key_path: str, default: Any = None) -> Any:
        if isinstance(self.cfg, Config):
            return self.cfg.get(key_path, default)
        return OmegaConf.select(self.cfg, key_path, default=default)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )

        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not query or not query.strip():
            raise ValueError("Query must be non-empty.")

        vec = self.embed_texts([query.strip()])
        return vec[0]

    def embedding_dimension(self) -> int:
        probe = self.embed_texts(["dimension_probe"])
        if probe.ndim != 2 or probe.shape[0] != 1:
            raise RuntimeError("Could not infer embedding dimension from embedding model.")
        return int(probe.shape[1])


def get_chunking_config(cfg: Config | DictConfig) -> ChunkingConfig:
    if isinstance(cfg, Config):
        rag_cfg = cfg.get("rag", {})
    else:
        rag_cfg = OmegaConf.select(cfg, "rag", default={})
    if isinstance(rag_cfg, DictConfig):
        rag_cfg = OmegaConf.to_container(rag_cfg, resolve=True)
    chunk_cfg = rag_cfg.get("chunking", {}) if isinstance(rag_cfg, dict) else {}

    chunk_size = int(chunk_cfg.get("chunk_size", 800))
    chunk_overlap = int(chunk_cfg.get("chunk_overlap", 120))

    if chunk_size <= 0:
        chunk_size = 800
    if chunk_overlap < 0:
        chunk_overlap = 0
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    return ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Simple token-agnostic chunking based on whitespace words."""
    if not text or not text.strip():
        return []

    words = text.split()
    if not words:
        return []

    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = max(1, chunk_size - chunk_overlap)
    chunks: list[str] = []

    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start += step

    return chunks


def chunk_document(text: str, cfg: Config | DictConfig) -> list[str]:
    chunk_cfg = get_chunking_config(cfg)
    return chunk_text(
        text=text,
        chunk_size=chunk_cfg.chunk_size,
        chunk_overlap=chunk_cfg.chunk_overlap,
    )
