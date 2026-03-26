"""End-to-end RAG pipeline that ties together chunking, embedding, retrieval, and LLM generation."""

from __future__ import annotations

import logging
import time
from typing import Any

from mlopsbootcamp.config import PipelineConfig
from mlopsbootcamp.rag.chunking import chunk_documents
from mlopsbootcamp.rag.parsing import parse_pdf_directory
from mlopsbootcamp.rag.embeddings import EmbeddingModel
from mlopsbootcamp.rag.retrieval import VectorStore
from mlopsbootcamp.eval.metrics import compute_answer_metrics
from mlopsbootcamp.utils.llm import LLMClient
from mlopsbootcamp.utils.mlflow_utils import init_experiment, log_latency_metrics, log_rag_experiment
from mlopsbootcamp.utils.tokens import count_tokens

logger = logging.getLogger(__name__)

# Default prompt template for RAG
_RAG_PROMPT_TEMPLATE = (
    "Answer the question based ONLY on the following context.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


class RAGPipeline:
    """High-level RAG pipeline that orchestrates chunking, embedding,
    retrieval, and LLM-based answer generation.

    Parameters
    ----------
    config:
        A ``PipelineConfig`` instance containing all sub-component settings.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

        # Initialise sub-components
        self.embedding_model = EmbeddingModel(model_name=config.embedding.model)
        self.vector_store = VectorStore(
            collection_name=config.retrieval.collection_name,
            path=config.vector_store.path,
        )
        self.llm = LLMClient(config=config)

        # MLflow experiment (lazy -- only set up when needed)
        self._mlflow_initialized = False

    # ------------------------------------------------------------------
    # MLflow helpers
    # ------------------------------------------------------------------

    def _ensure_mlflow(self) -> None:
        """Initialise the MLflow experiment if not already done."""
        if not self._mlflow_initialized:
            init_experiment(
                experiment_name=self.config.mlflow.experiment_name,
                tracking_uri=self.config.mlflow.tracking_uri,
            )
            self._mlflow_initialized = True

    # ------------------------------------------------------------------
    # PDF loading
    # ------------------------------------------------------------------

    def load_pdfs(self, pdf_directory: str) -> list[str]:
        """Parse all PDFs in a directory using Docling and return texts.

        Parameters
        ----------
        pdf_directory:
            Path to directory containing PDF files.

        Returns
        -------
        list[str]
            Extracted text from each PDF.
        """
        docs = parse_pdf_directory(pdf_directory)
        return [d["text"] for d in docs]

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_documents(self, documents: list[str]) -> list[dict]:
        """Chunk, embed, and store documents in the vector store.

        Parameters
        ----------
        documents:
            Raw document texts to index.

        Returns
        -------
        list[dict]
            The generated chunks (useful for inspection / debugging).
        """
        logger.info("Chunking %d documents ...", len(documents))
        chunks = chunk_documents(
            documents,
            chunk_size=self.config.chunking.chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
        )
        logger.info("Generated %d chunks.", len(chunks))

        if not chunks:
            logger.warning("No chunks generated — check that documents are non-empty.")
            return chunks

        logger.info("Embedding chunks ...")
        texts = [c["text"] for c in chunks]
        embeddings = self.embedding_model.embed(texts)

        if not embeddings:
            logger.warning("No embeddings generated.")
            return chunks

        # Create collection with the correct vector dimension
        dimension = len(embeddings[0])
        self.vector_store.create_collection(dimension=dimension)

        logger.info("Upserting chunks into vector store ...")
        self.vector_store.add_documents(chunks, embeddings)

        return chunks

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, question: str) -> dict[str, Any]:
        """Retrieve relevant context and generate an answer.

        Parameters
        ----------
        question:
            The user's natural-language question.

        Returns
        -------
        dict
            A dictionary with keys ``answer``, ``contexts``,
            ``latency_seconds``, and ``token_estimate``.
        """
        start = time.perf_counter()

        # 1. Embed the query
        query_embedding = self.embedding_model.embed_query(question)

        # 2. Retrieve relevant chunks
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=self.config.retrieval.top_k,
        )

        # 3. Build the prompt
        context_text = "\n\n---\n\n".join(r["text"] for r in results)
        prompt = _RAG_PROMPT_TEMPLATE.format(context=context_text, question=question)

        messages = [
            {"role": "system", "content": "You are a helpful financial analyst assistant."},
            {"role": "user", "content": prompt},
        ]

        # 4. Call the LLM
        answer = self.llm.chat(messages)

        elapsed = time.perf_counter() - start

        return {
            "answer": answer,
            "contexts": results,
            "latency_seconds": round(elapsed, 4),
            "token_estimate": count_tokens(prompt + (answer or "")),
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, eval_questions: list[dict[str, Any]]) -> dict[str, Any]:
        """Run evaluation questions through the pipeline and return aggregate scores.

        Each item in *eval_questions* should be a dict with at least a
        ``question`` key.  An optional ``expected_answer`` key enables
        simple exact-match scoring.

        Parameters
        ----------
        eval_questions:
            List of evaluation items.

        Returns
        -------
        dict
            Aggregated results with ``individual_results``, ``latencies``,
            ``scores``, and ``latency_metrics``.
        """
        self._ensure_mlflow()

        individual_results: list[dict[str, Any]] = []
        latencies: list[float] = []
        scores: list[float] = []

        for item in eval_questions:
            question = item["question"]
            expected = item.get("expected_answer", item.get("answer", None))

            result = self.query(question)
            latencies.append(result["latency_seconds"])

            # Compute rich metrics: exact match, ROUGE-L, token P/R/F1
            if expected is not None:
                metrics = compute_answer_metrics(result["answer"] or "", expected)
            else:
                metrics = {
                    "exact_match": 0.0, "rouge_l_precision": 0.0,
                    "rouge_l_recall": 0.0, "rouge_l_f1": 0.0,
                    "token_precision": 0.0, "token_recall": 0.0, "token_f1": 0.0,
                }

            scores.append(metrics["rouge_l_f1"])  # Use ROUGE-L F1 as primary score

            individual_results.append(
                {
                    "question": question,
                    "answer": result["answer"],
                    "expected": expected,
                    "latency": result["latency_seconds"],
                    **metrics,
                }
            )

        latency_metrics = log_latency_metrics(latencies)
        n = len(individual_results) or 1

        # Compute aggregate metrics
        avg_rouge_l_f1 = sum(r["rouge_l_f1"] for r in individual_results) / n
        avg_token_f1 = sum(r["token_f1"] for r in individual_results) / n
        avg_token_precision = sum(r["token_precision"] for r in individual_results) / n
        avg_token_recall = sum(r["token_recall"] for r in individual_results) / n
        accuracy = sum(r["exact_match"] for r in individual_results) / n

        # Log to MLflow
        params = {
            "llm_model": self.config.llm.model,
            "embedding_model": self.config.embedding.model,
            "chunk_size": self.config.chunking.chunk_size,
            "chunk_overlap": self.config.chunking.chunk_overlap,
            "top_k": self.config.retrieval.top_k,
            "temperature": self.config.llm.temperature,
        }
        metrics = {
            "accuracy": round(accuracy, 4),
            "rouge_l_f1": round(avg_rouge_l_f1, 4),
            "token_precision": round(avg_token_precision, 4),
            "token_recall": round(avg_token_recall, 4),
            "token_f1": round(avg_token_f1, 4),
            "num_questions": len(eval_questions),
            **latency_metrics,
        }
        log_rag_experiment(params=params, metrics=metrics)

        return {
            "individual_results": individual_results,
            "latencies": latencies,
            "latency_metrics": latency_metrics,
            "avg_score": avg_rouge_l_f1,
            "accuracy": accuracy,
            "rouge_l_f1": avg_rouge_l_f1,
            "token_precision": avg_token_precision,
            "token_recall": avg_token_recall,
            "token_f1": avg_token_f1,
        }
