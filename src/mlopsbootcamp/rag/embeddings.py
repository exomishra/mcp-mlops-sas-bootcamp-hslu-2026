"""Embedding model wrapper using sentence-transformers."""

from __future__ import annotations

from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Wrapper around a sentence-transformers embedding model.

    Parameters
    ----------
    model_name:
        Name of the sentence-transformers model to load.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts.

        Parameters
        ----------
        texts:
            Strings to embed.

        Returns
        -------
        list[list[float]]
            One embedding vector per input text.
        """
        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return [vec.tolist() for vec in embeddings]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string.

        Parameters
        ----------
        query:
            The query text.

        Returns
        -------
        list[float]
            The embedding vector for the query.
        """
        embedding = self._model.encode([query], convert_to_numpy=True)
        return embedding[0].tolist()
