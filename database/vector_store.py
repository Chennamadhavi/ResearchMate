"""Sentence-Transformers + ChromaDB vector store scoped to uploaded papers."""

from __future__ import annotations

import os
import uuid
from typing import Any, Sequence

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from processing.text_chunker import TextChunk

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class VectorStoreError(RuntimeError):
    """Raised when embedding generation or ChromaDB operations fail."""


class PaperVectorStore:
    """Session-scoped ChromaDB vector store backed by Sentence Transformers."""

    def __init__(
        self,
        collection_name: str | None = None,
        persist_directory: str | None = None,
        embedding_model_name: str | None = None,
    ) -> None:
        load_dotenv(override=False)
        self.model_name = (
            embedding_model_name
            or os.getenv("EMBEDDING_MODEL")
            or DEFAULT_EMBEDDING_MODEL
        ).strip()
        self.collection_name = collection_name or f"researchmate_{uuid.uuid4().hex[:10]}"
        self.persist_directory = persist_directory

        try:
            if persist_directory:
                self._client = chromadb.PersistentClient(path=persist_directory)
            else:
                self._client = chromadb.EphemeralClient()
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize ChromaDB client: {exc}") from exc

        self._embedder: SentenceTransformer | None = None
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _get_embedder(self) -> SentenceTransformer:
        """Lazily load the SentenceTransformer model on first use."""
        if self._embedder is None:
            try:
                self._embedder = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to load SentenceTransformer model '{self.model_name}': {exc}"
                ) from exc
        return self._embedder

    def index_chunks(self, chunks: Sequence[TextChunk]) -> int:
        """Embed and store paper text chunks in the scoped ChromaDB collection."""
        if not chunks:
            return 0

        embedder = self._get_embedder()
        texts = [c.text for c in chunks]
        try:
            embeddings = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            embedding_list = [emb.tolist() for emb in embeddings]
        except Exception as exc:
            raise VectorStoreError(f"Failed to compute chunk embeddings: {exc}") from exc

        ids = [c.chunk_id for c in chunks]
        metadatas: list[dict[str, Any]] = [
            {
                "paper_id": c.paper_id,
                "filename": c.filename,
                "page_number": int(c.page_number),
                "section": c.section,
                "chunk_index": int(c.chunk_index),
            }
            for c in chunks
        ]

        try:
            # Upsert in batches to stay well below SQLite/Chroma batch limits
            batch_size = 100
            for start in range(0, len(ids), batch_size):
                end = start + batch_size
                self._collection.upsert(
                    ids=ids[start:end],
                    embeddings=embedding_list[start:end],
                    documents=texts[start:end],
                    metadatas=metadatas[start:end],
                )
        except Exception as exc:
            raise VectorStoreError(f"Failed to store chunks in ChromaDB: {exc}") from exc

        return len(chunks)

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        paper_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks scoped to this collection (and optionally one paper)."""
        if not query_text.strip():
            return []

        count = self._collection.count()
        if count == 0:
            return []

        embedder = self._get_embedder()
        try:
            q_emb = embedder.encode([query_text], show_progress_bar=False, normalize_embeddings=True)[0].tolist()
        except Exception as exc:
            raise VectorStoreError(f"Failed to encode query text: {exc}") from exc

        where_filter = {"paper_id": paper_id} if paper_id else None
        n_results = min(max(1, top_k), count)

        try:
            results = self._collection.query(
                query_embeddings=[q_emb],
                n_results=n_results,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB query failed: {exc}") from exc

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        hits: list[dict[str, Any]] = []
        for doc_text, meta, dist in zip(documents, metadatas, distances):
            similarity = round(max(0.0, 1.0 - float(dist)), 4)
            hits.append(
                {
                    "text": doc_text,
                    "paper_id": meta.get("paper_id", ""),
                    "filename": meta.get("filename", ""),
                    "page_number": meta.get("page_number", 0),
                    "section": meta.get("section", "Body"),
                    "similarity": similarity,
                }
            )
        return hits

    def count(self) -> int:
        """Return total indexed chunks in this scoped collection."""
        return self._collection.count()

    def clear(self) -> None:
        """Delete and recreate the collection to clean up session data."""
        try:
            self._client.delete_collection(name=self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to clear ChromaDB collection: {exc}") from exc
