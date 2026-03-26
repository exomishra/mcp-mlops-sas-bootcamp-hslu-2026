"""Vector store wrapper using Qdrant in local (embedded) mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


class VectorStore:
    """Thin wrapper around a local Qdrant vector database.

    Parameters
    ----------
    collection_name:
        Name of the Qdrant collection.
    path:
        Filesystem path for on-disk storage.  Qdrant runs in embedded
        (local) mode -- no external server is required.
    """

    def __init__(
        self,
        collection_name: str = "financebench",
        path: str = ":memory:",
    ) -> None:
        self.collection_name = collection_name
        self.path = path

        if path == ":memory:":
            self._client = QdrantClient(":memory:")
        else:
            Path(path).mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=path)

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def create_collection(self, dimension: int) -> None:
        """Create (or recreate) the vector collection.

        Parameters
        ----------
        dimension:
            Dimensionality of the embedding vectors.
        """
        self._client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=dimension,
                distance=Distance.COSINE,
            ),
        )

    # ------------------------------------------------------------------
    # Document operations
    # ------------------------------------------------------------------

    def add_documents(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        """Upsert document chunks with their embeddings.

        Parameters
        ----------
        chunks:
            List of chunk dicts (as produced by
            :func:`~mlopsbootcamp.rag.chunking.chunk_documents`).
        embeddings:
            Corresponding embedding vectors, one per chunk.
        """
        points = [
            PointStruct(
                id=idx,
                vector=embedding,
                payload={
                    "text": chunk["text"],
                    "doc_id": chunk["doc_id"],
                    "chunk_id": chunk["chunk_id"],
                    "metadata": chunk.get("metadata", {}),
                },
            )
            for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]

        # Upsert in a single batch
        self._client.upsert(collection_name=self.collection_name, points=points)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return the top-k most similar chunks.

        Parameters
        ----------
        query_embedding:
            Embedding vector for the query.
        top_k:
            Number of results to return.

        Returns
        -------
        list[dict]
            Each dict contains ``text``, ``doc_id``, ``chunk_id``,
            ``metadata``, and ``score``.
        """
        response = self._client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=top_k,
        )

        return [
            {
                "text": hit.payload.get("text", ""),
                "doc_id": hit.payload.get("doc_id", ""),
                "chunk_id": hit.payload.get("chunk_id", ""),
                "metadata": hit.payload.get("metadata", {}),
                "score": hit.score,
            }
            for hit in response.points
        ]
