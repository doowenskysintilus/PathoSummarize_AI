from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

try:
    from ..utils.config import Config, ConfigError
except ImportError:
    from utils.config import Config, ConfigError

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorDocument:
    doc_id: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RetrievedDocument:
    doc_id: str
    text: str
    metadata: dict[str, Any]
    score: float


class BaseVectorStore(ABC):
    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def add_documents(self, documents: list[VectorDocument], embeddings: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def similarity_search(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedDocument]:
        raise NotImplementedError

    @abstractmethod
    def persist(self) -> None:
        raise NotImplementedError


class FAISSVectorStore(BaseVectorStore):
    """FAISS-backed vector store with local persistence."""

    def __init__(self, persist_dir: Path, embedding_dim: int) -> None:
        super().__init__(persist_dir)

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be > 0 for FAISSVectorStore")

        self.embedding_dim = embedding_dim
        self.docs_path = self.persist_dir / "documents.json"
        self.index_path = self.persist_dir / "faiss.index"

        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError("faiss is required for FAISSVectorStore. Install faiss-cpu or faiss-gpu.") from exc

        self._faiss = faiss
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.documents: list[VectorDocument] = []

        if self.index_path.exists() and self.docs_path.exists():
            self._load_from_disk()

    def add_documents(self, documents: list[VectorDocument], embeddings: np.ndarray) -> None:
        if len(documents) == 0:
            return

        if embeddings.ndim != 2 or embeddings.shape[0] != len(documents):
            raise ValueError("Embeddings shape mismatch in FAISSVectorStore.add_documents")

        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, got {embeddings.shape[1]}"
            )

        vectors = np.asarray(embeddings, dtype=np.float32)

        self.index.add(vectors)
        self.documents.extend(documents)

        LOGGER.info("FAISS store now contains %s documents.", len(self.documents))

    def similarity_search(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedDocument]:
        if len(self.documents) == 0:
            return []

        if query_embedding.ndim == 1:
            query = query_embedding.reshape(1, -1)
        else:
            query = query_embedding

        query = np.asarray(query, dtype=np.float32)

        k = min(max(1, top_k), len(self.documents))
        scores, indices = self.index.search(query, k)

        out: list[RetrievedDocument] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            doc = self.documents[int(idx)]
            out.append(
                RetrievedDocument(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    metadata=doc.metadata,
                    score=float(score),
                )
            )

        return out

    def persist(self) -> None:
        self._faiss.write_index(self.index, str(self.index_path))
        with self.docs_path.open("w", encoding="utf-8") as f:
            json.dump([doc.__dict__ for doc in self.documents], f, ensure_ascii=False, indent=2)

        LOGGER.info("Persisted FAISS vector store to %s", self.persist_dir)

    def _load_from_disk(self) -> None:
        self.index = self._faiss.read_index(str(self.index_path))

        with self.docs_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        self.documents = [
            VectorDocument(
                doc_id=str(item.get("doc_id", "")),
                text=str(item.get("text", "")),
                metadata=dict(item.get("metadata", {})),
            )
            for item in payload
        ]

        LOGGER.info("Loaded FAISS vector store with %s documents.", len(self.documents))


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB-backed vector store with persistent collection."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        super().__init__(persist_dir)

        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("chromadb is required for ChromaVectorStore. Install with pip install chromadb") from exc

        self._chroma = chromadb
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

    def add_documents(self, documents: list[VectorDocument], embeddings: np.ndarray) -> None:
        if len(documents) == 0:
            return

        if embeddings.ndim != 2 or embeddings.shape[0] != len(documents):
            raise ValueError("Embeddings shape mismatch in ChromaVectorStore.add_documents")

        ids = [doc.doc_id for doc in documents]
        texts = [doc.text for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=np.asarray(embeddings, dtype=np.float32).tolist(),
        )

        LOGGER.info("Upserted %s documents into Chroma collection '%s'.", len(documents), self.collection_name)

    def similarity_search(self, query_embedding: np.ndarray, top_k: int) -> list[RetrievedDocument]:
        vector = np.asarray(query_embedding, dtype=np.float32)
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)

        result = self.collection.query(
            query_embeddings=vector.tolist(),
            n_results=max(1, top_k),
            include=["documents", "metadatas", "distances"],
        )

        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        ids = (result.get("ids") or [[]])[0]

        out: list[RetrievedDocument] = []
        for doc_id, text, meta, distance in zip(ids, docs, metas, distances, strict=False):
            score = 1.0 - float(distance)
            out.append(
                RetrievedDocument(
                    doc_id=str(doc_id),
                    text=str(text),
                    metadata=dict(meta or {}),
                    score=score,
                )
            )

        return out

    def persist(self) -> None:
        LOGGER.info("Chroma persistence is handled automatically at %s", self.persist_dir)


def create_vector_store(
    cfg: Config | DictConfig,
    embedding_dim: int,
    backend: str | None = None,
    collection_name: str | None = None,
) -> BaseVectorStore:
    if isinstance(cfg, Config):
        rag_cfg = cfg.get("rag", {})
        project_root = cfg.project_root
        artifacts_dir_cfg = cfg.get("paths.artifacts_dir", "artifacts")
    else:
        rag_cfg = OmegaConf.select(cfg, "rag", default={})
        project_root = Path(str(OmegaConf.select(cfg, "paths.project_root", default=Path.cwd()))).resolve()
        artifacts_dir_cfg = OmegaConf.select(cfg, "paths.artifacts_dir", default="artifacts")

    if isinstance(rag_cfg, DictConfig):
        rag_cfg = OmegaConf.to_container(rag_cfg, resolve=True)
    if not isinstance(rag_cfg, dict):
        rag_cfg = {}

    store_cfg = rag_cfg.get("store", {}) if isinstance(rag_cfg.get("store", {}), dict) else {}

    selected_backend = (backend or str(store_cfg.get("backend", "faiss"))).strip().lower()

    default_persist = Path(str(artifacts_dir_cfg)) / "vector_store"
    persist_dir = Path(str(store_cfg.get("persist_dir", default_persist)))
    if not persist_dir.is_absolute():
        persist_dir = (project_root / persist_dir).resolve()

    selected_collection = (
        collection_name
        or str(store_cfg.get("collection_name", "patient_journey_rag")).strip()
        or "patient_journey_rag"
    )

    if selected_backend == "faiss":
        return FAISSVectorStore(persist_dir=persist_dir, embedding_dim=embedding_dim)

    if selected_backend in {"chroma", "chromadb"}:
        return ChromaVectorStore(persist_dir=persist_dir, collection_name=selected_collection)

    raise ConfigError("Unsupported RAG backend. Use 'faiss' or 'chromadb'.")
