"""Simple character-based document chunking with overlap."""

from __future__ import annotations

def chunk_documents(
    documents: list[str],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[dict]:
    """Split documents into overlapping text chunks.

    Each chunk is returned as a dictionary containing the text, the
    originating document ID, a unique chunk ID, and metadata.

    Parameters
    ----------
    documents:
        List of document strings to chunk.
    chunk_size:
        Maximum number of characters per chunk.
    chunk_overlap:
        Number of overlapping characters between consecutive chunks from
        the same document.

    Returns
    -------
    list[dict]
        List of chunk dictionaries with keys ``text``, ``doc_id``,
        ``chunk_id``, and ``metadata``.
    """
    all_chunks: list[dict] = []

    for doc_idx, doc_text in enumerate(documents):
        doc_id = f"doc-{doc_idx}"
        start = 0
        chunk_index = 0

        while start < len(doc_text):
            end = start + chunk_size
            chunk_text = doc_text[start:end]

            all_chunks.append(
                {
                    "text": chunk_text,
                    "doc_id": doc_id,
                    "chunk_id": f"{doc_id}-chunk-{chunk_index}",
                    "metadata": {
                        "doc_index": doc_idx,
                        "chunk_index": chunk_index,
                        "start_char": start,
                        "end_char": min(end, len(doc_text)),
                    },
                }
            )

            # Advance by (chunk_size - overlap) so consecutive chunks share
            # `chunk_overlap` characters.
            step = chunk_size - chunk_overlap
            if step <= 0:
                step = chunk_size  # safety: avoid infinite loop
            start += step
            chunk_index += 1

    return all_chunks
