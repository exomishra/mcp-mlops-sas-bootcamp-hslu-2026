"""FastAPI application for serving the RAG pipeline.

Provides a ``/ask`` endpoint that accepts a question and returns the
generated answer together with retrieved context and latency info.
"""

from __future__ import annotations

import asyncio
import time
from functools import partial
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from mlopsbootcamp.config import PipelineConfig, load_config
from mlopsbootcamp.utils.llm import LLMClient


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    """Incoming question payload."""
    question: str


class AskResponse(BaseModel):
    """Response with the generated answer, context, and timing."""
    answer: str
    context: list[str]
    latency_ms: float


class HealthResponse(BaseModel):
    """Health-check response."""
    status: str


# ---------------------------------------------------------------------------
# Application state (populated at startup)
# ---------------------------------------------------------------------------

class _AppState:
    """Mutable container for objects initialised at startup."""

    config: PipelineConfig | None = None
    llm_client: LLMClient | None = None


_state = _AppState()


# ---------------------------------------------------------------------------
# RAG helper (lightweight — students will extend this in the rag module)
# ---------------------------------------------------------------------------

def _run_rag_pipeline(question: str) -> dict[str, Any]:
    """Run a minimal RAG-style query using the loaded config.

    This is intentionally simple so students can replace or extend it
    once the full retrieval pipeline is built.  For now it sends the
    question directly to the LLM without retrieval.
    """
    assert _state.llm_client is not None, "App not initialised"

    # Placeholder: in a full setup, retrieval happens here
    context_chunks: list[str] = []

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Answer the user's question "
                "concisely. If context is provided, base your answer on it."
            ),
        },
        {"role": "user", "content": question},
    ]
    answer = _state.llm_client.chat(messages)

    return {"answer": answer, "context": context_chunks}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_app(config_path: str = "configs/rag_pipeline.yaml") -> FastAPI:
    """Create and configure the FastAPI application.

    Parameters
    ----------
    config_path:
        Path to the YAML configuration file.  Defaults to the
        project-level ``configs/rag_pipeline.yaml``.

    Returns
    -------
    FastAPI
        A fully configured FastAPI instance ready to be served.
    """
    app = FastAPI(
        title="MLOps Bootcamp RAG API",
        description="Serve a RAG pipeline for the HSLU MLOps bootcamp.",
        version="0.1.0",
    )

    # -- CORS middleware -----------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -- Startup event -------------------------------------------------------
    @app.on_event("startup")
    async def _startup() -> None:
        resolved = Path(config_path)
        _state.config = load_config(resolved if resolved.exists() else None)
        _state.llm_client = LLMClient(config=_state.config)

    # -- Routes --------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Health-check endpoint."""
        return HealthResponse(status="ok")

    @app.post("/ask", response_model=AskResponse)
    async def ask(payload: AskRequest) -> AskResponse:
        """Answer a question using the RAG pipeline.

        Runs the pipeline in a thread executor so the event loop stays free
        for handling other concurrent requests.
        """
        start = time.perf_counter()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, partial(_run_rag_pipeline, payload.question))
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return AskResponse(
            answer=result["answer"],
            context=result["context"],
            latency_ms=round(elapsed_ms, 2),
        )

    return app


# ---------------------------------------------------------------------------
# Default app instance (for ``uvicorn mlopsbootcamp.serving.app:app``)
# ---------------------------------------------------------------------------

app = create_app()
