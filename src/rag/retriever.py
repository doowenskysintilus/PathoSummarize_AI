from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

try:
    from ..utils.config import Config, get_config
    from .embedding import EmbeddingService, chunk_document
    from .vector_store import (
        BaseVectorStore,
        RetrievedDocument,
        VectorDocument,
        create_vector_store,
    )
except ImportError:
    from rag.embedding import EmbeddingService, chunk_document
    from rag.vector_store import (
        BaseVectorStore,
        RetrievedDocument,
        VectorDocument,
        create_vector_store,
    )
    from utils.config import Config, get_config

LOGGER = logging.getLogger(__name__)


class RAGRetriever:
    """Modular retriever orchestrating embeddings + vector store backend."""

    def __init__(
        self,
        cfg: Config | DictConfig,
        backend: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.embedding_service = EmbeddingService(cfg=cfg)

        dim = self.embedding_service.embedding_dimension()
        self.vector_store: BaseVectorStore = create_vector_store(
            cfg=cfg,
            embedding_dim=dim,
            backend=backend,
            collection_name=collection_name,
        )

        if isinstance(cfg, Config):
            rag_cfg = cfg.get("rag", {})
        else:
            rag_cfg = OmegaConf.select(cfg, "rag", default={})
        if isinstance(rag_cfg, DictConfig):
            rag_cfg = OmegaConf.to_container(rag_cfg, resolve=True)
        if not isinstance(rag_cfg, dict):
            rag_cfg = {}

        retrieval_cfg = rag_cfg.get("retrieval", {}) if isinstance(rag_cfg.get("retrieval", {}), dict) else {}
        self.default_top_k = int(retrieval_cfg.get("top_k", 4))

    @classmethod
    def from_project_root(
        cls,
        project_root: str | Path | None = None,
        backend: str | None = None,
        collection_name: str | None = None,
    ) -> RAGRetriever:
        cfg = get_config(project_root=project_root, required_env_vars=["APP_ENV"])
        return cls(cfg=cfg, backend=backend, collection_name=collection_name)

    def index_documents(
        self,
        documents: list[VectorDocument],
    ) -> None:
        if not documents:
            LOGGER.warning("No documents provided for indexing.")
            return

        texts = [doc.text for doc in documents]
        embeddings = self.embedding_service.embed_texts(texts)
        self.vector_store.add_documents(documents, embeddings)
        self.vector_store.persist()

        LOGGER.info("Indexed %s documents.", len(documents))

    def index_texts(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        ids: list[str] | None = None,
    ) -> None:
        documents: list[VectorDocument] = []
        for i, text in enumerate(texts):
            if not text or not text.strip():
                continue

            doc_id = ids[i] if ids and i < len(ids) else f"doc_{i}"
            metadata = metadatas[i] if metadatas and i < len(metadatas) else {}
            documents.append(
                VectorDocument(
                    doc_id=str(doc_id),
                    text=text.strip(),
                    metadata=dict(metadata),
                )
            )

        self.index_documents(documents)

    def index_long_documents(
        self,
        records: list[dict[str, Any]],
        text_key: str = "text",
        id_key: str = "id",
    ) -> None:
        documents: list[VectorDocument] = []

        for i, record in enumerate(records):
            base_id = str(record.get(id_key, f"record_{i}"))
            raw_text = str(record.get(text_key, "") or "")
            if not raw_text.strip():
                continue

            chunks = chunk_document(raw_text, cfg=self.cfg)
            for chunk_idx, chunk in enumerate(chunks):
                documents.append(
                    VectorDocument(
                        doc_id=f"{base_id}::chunk_{chunk_idx}",
                        text=chunk,
                        metadata={"source_id": base_id, "chunk_idx": chunk_idx},
                    )
                )

        self.index_documents(documents)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedDocument]:
        if not query or not query.strip():
            raise ValueError("Query must be non-empty.")

        k = int(top_k) if top_k is not None else self.default_top_k
        k = max(1, k)

        query_embedding = self.embedding_service.embed_query(query)
        results = self.vector_store.similarity_search(query_embedding, top_k=k)

        LOGGER.info("Retrieved %s documents for query.", len(results))
        return results

    def build_context(self, query: str, top_k: int | None = None) -> str:
        docs = self.retrieve(query=query, top_k=top_k)
        if not docs:
            return ""

        context_blocks = []
        for doc in docs:
            context_blocks.append(doc.text.strip())
        return "\n\n".join(context_blocks).strip()

    def augment_input_with_context(
        self,
        patient_text: str,
        retrieval_query: str | None = None,
        top_k: int | None = None,
    ) -> str:
        """Build RAG-augmented text compatible with LoRA summarization prompts."""
        if not patient_text or not patient_text.strip():
            raise ValueError("patient_text must be non-empty.")

        query = retrieval_query.strip() if retrieval_query else patient_text.strip()
        context = self.build_context(query=query, top_k=top_k)

        if not context:
            return patient_text.strip()

        return (
            "[RETRIEVED_CONTEXT]\n"
            f"{context}\n\n"
            "[PATIENT_TEXT]\n"
            f"{patient_text.strip()}"
        )


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {file_path}")

    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            payload = line.strip()
            if not payload:
                continue
            try:
                item = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {file_path}:{line_no}: {exc}") from exc
            if isinstance(item, dict):
                rows.append(item)

    return rows
