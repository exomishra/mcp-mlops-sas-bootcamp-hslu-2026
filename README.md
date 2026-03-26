# MCP, MLOps & Agents Bootcamp — HSLU 2026

A two-day hands-on bootcamp covering the full lifecycle of production LLM systems — from reproducibility and automation to MCP tooling, evaluation, and autonomous agents.

Delivered as part of the [CAS Applied Data Intelligence](https://www.hslu.ch/de-ch/informatik/weiterbildung/applied-data-intelligence/sas-llms-and-ai-agents/) at HSLU.

---

## Lessons

### Day 1 — MLOps & LLMOps

| Block | Topic | Type | Notebook |
|-------|-------|------|----------|
| 0 | Setup Check | Hands-on | [check_setup.ipynb](00_setup/check_setup.ipynb) |
| 1 | Reproducibility | Theory | — |
| 2 | Reproducibility | Hands-on | [01_rag_experiments.ipynb](01_reproducibility/01_rag_experiments.ipynb) |
| 3 | Automation | Theory | — |
| 4 | Automation | Hands-on | [01_quality_gates.ipynb](02_automation/01_quality_gates.ipynb) |
| 5 | Scaling | Theory | — |
| 6 | Scaling | Hands-on | [01_fastapi_serving.ipynb](03_scaling/01_fastapi_serving.ipynb) |
| 7 | Monitoring & Governance | Theory | — |
| 8 | Break + Q&A | Discussion | — |

### Day 2 — MCP, Evaluation, Assistants & Agents

| Block | Topic | Type | Notebook |
|-------|-------|------|----------|
| 1 | MCP | Theory | — |
| 2 | MCP | Hands-on | [01_mcp_server.ipynb](04_mcp/01_mcp_server.ipynb) |
| 3 | LLM as Judge | Theory | — |
| 4 | LLM as Judge | Hands-on | [01_judge_evaluation.ipynb](05_llm_as_judge/01_judge_evaluation.ipynb) |
| 5 | LLM as Assistant | Theory | — |
| 6 | LLM as Assistant | Hands-on | [01_context_management.ipynb](06_assistant/01_context_management.ipynb) |
| 7 | Agents | Theory | — |
| 8 | Agents | Hands-on | [01_react_agent.ipynb](07_agents/01_react_agent.ipynb) |

---

## Quick Start

```bash
git clone https://github.com/exomishra/mcp-mlops-sas-bootcamp-hslu-2026.git
cd mcp-mlops-sas-bootcamp-hslu-2026
cp .env.example .env       # then add your GROQ_API_KEY (see setup guide)
uv venv && uv sync
uv run --with jupyter jupyter lab
```

For detailed instructions, see:

- **[setup_instructions.md](./setup_instructions.md)** — full setup guide (prerequisites, LLM API key, configuration)
- **[background_setup.md](./background_setup.md)** — terminal, IDE, Python, Git, uv basics (if needed)

---

## Repository Structure

```
mcp-mlops-sas-bootcamp-hslu-2026/
├── README.md
├── setup_instructions.md         # Full setup guide
├── background_setup.md           # Terminal, IDE, Python, Git, uv basics
├── .env.example                  # Template for API keys
├── pyproject.toml
├── justfile                      # Quick commands (just setup, just lab, etc.)
├── configs/
│   └── rag_pipeline.yaml         # LLM provider, chunking, retrieval settings
├── data/
│   └── eval_questions.json       # FinanceBench evaluation questions
├── 00_setup/                     # Setup verification notebook
├── 01_reproducibility/           # Block 2: RAG experiments with MLflow
├── 02_automation/                # Block 4: Quality gates with pytest
├── 03_scaling/                   # Block 6: FastAPI serving + latency
├── 04_mcp/                       # Block 2: MCP server building
├── 05_llm_as_judge/              # Block 4: LLM-as-Judge evaluation
├── 06_assistant/                 # Block 6: Context management
├── 07_agents/                    # Block 8: ReAct agent building
└── src/mlopsbootcamp/            # Reusable Python package
    ├── rag/                      # RAG pipeline (parsing, chunking, retrieval)
    ├── eval/                     # Evaluation (metrics, LLM judge)
    ├── serving/                  # FastAPI app, latency helpers
    ├── agents/                   # ReAct loop, tools, memory
    └── utils/                    # LLM client, MLflow, tokens, viz
```

---

## Technology Stack

| Component | Tool | Purpose |
|-----------|------|---------|
| LLM Inference | [Groq](https://groq.com) (free) | Fast LLM API (Llama 3.3 70B) |
| Embeddings | sentence-transformers | Document and query embeddings |
| Vector Store | Qdrant (local) | Vector storage and retrieval |
| Experiment Tracking | MLflow | Parameters, metrics, artifacts |
| API Serving | FastAPI | REST API for the RAG pipeline |
| Testing | pytest | Automated quality gates |
| Tool Protocol | MCP (Python SDK) | LLM-to-tool connectivity |
| PDF Parsing | Docling | Financial document extraction |
| Package Management | uv | Fast dependency resolution |

---

## License

- **Code:** [MIT License](./LICENSE)
- **Teaching materials** (docs, notebooks): [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)

---

## Citation

> Mishra, L. (2026). *MCP, MLOps & Agents Bootcamp (HSLU 2026)*. Lucerne University of Applied Sciences and Arts (HSLU). https://github.com/exomishra/mcp-mlops-sas-bootcamp-hslu-2026

```bibtex
@misc{mishra2026mlopsbootcamp,
  author       = {Lokesh Mishra},
  title        = {MCP, MLOps \& Agents Bootcamp (HSLU 2026)},
  year         = {2026},
  howpublished = {\url{https://github.com/exomishra/mcp-mlops-sas-bootcamp-hslu-2026}},
  note         = {Lucerne University of Applied Sciences and Arts (HSLU)}
}
```
