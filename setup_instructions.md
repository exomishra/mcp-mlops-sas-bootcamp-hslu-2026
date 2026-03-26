# Setup Instructions

Complete setup guide for the MCP, MLOps & Agents Bootcamp.

---

## What we assume

This bootcamp assumes you are comfortable with:

- **Terminal / command line** — navigating directories, running commands
- **An IDE** — we strongly recommend [VS Code](https://code.visualstudio.com/) with the Python and Jupyter extensions
- **Python package management** — installing packages, using virtual environments
- **Switching Python versions** — ensuring you have Python 3.10+
- **Git basics** — clone, commit, push

If any of these are unfamiliar, read **[background_setup.md](./background_setup.md)** first — it covers each topic with concise instructions for macOS, Linux, and Windows.

---

## 1. Prerequisites

Before starting, make sure you have:

- **Python 3.10+** — check with `python --version` (see [background_setup.md](./background_setup.md#python) if you need to install or switch versions)
- **Git** — check with `git --version` (see [background_setup.md](./background_setup.md#git) if not installed)

---

## 2. Install uv (Python package manager)

`uv` is a fast Python package manager that handles virtual environments and dependencies.

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# macOS (Homebrew)
brew install uv

# Windows
pip install uv
```

For other options, see the [official uv docs](https://docs.astral.sh/uv/getting-started/installation/).

---

## 3. Clone and install

```bash
git clone https://github.com/exomishra/mcp-mlops-sas-bootcamp-hslu-2026.git
cd mcp-mlops-sas-bootcamp-hslu-2026

uv venv
uv sync
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows
```

---

## 4. Set up the LLM API key

### Why not local models?

Running LLMs locally via Ollama requires a GPU for usable speeds. On CPU-only machines (typical student laptops), even small models take **10-15 minutes per response** — not practical for classroom exercises.

| Setup | Model | Response time | Quality |
|-------|-------|--------------|---------|
| CPU-only (Ollama) | gemma3:1b | ~12 min | Low |
| CPU-only (Ollama) | qwen3.5:4b | ~18 min | Medium |
| GPU (Ollama) | qwen3.5:4b | ~2-5 sec | Medium |
| **Groq API (free)** | **Llama 3.3 70B** | **<1 sec** | **High** |

### Our recommendation: Groq

[Groq](https://groq.com) provides free LLM inference with no credit card required. It delivers 300+ tokens/second — faster than most GPU setups.

**Why Groq:**
- Free tier — no credit card, no billing
- Fast — sub-second responses
- High quality — Llama 3.3 70B is significantly better than any local small model
- OpenAI-compatible API — works with our existing code, no changes needed

### Get your API key (2 minutes)

1. Go to [console.groq.com](https://console.groq.com) and sign up (free, no credit card)
2. Navigate to **API Keys** → **Create new key**
3. Copy the key (starts with `gsk_`)

### Add the key to your environment

```bash
# Option A: Copy .env.example and fill in your key
cp .env.example .env
# Then edit .env and replace gsk_your_key_here with your actual key

# Option B: Export directly (add to ~/.zshrc or ~/.bashrc to persist)
export GROQ_API_KEY="gsk_your_key_here"

# Option C: Windows PowerShell
$env:GROQ_API_KEY="gsk_your_key_here"
```

The `.env` file is gitignored — your key stays private.

### Alternatives (if Groq is unavailable)

- [Google Gemini](https://aistudio.google.com/) — free tier, 1500 requests/day
- [OpenRouter](https://openrouter.ai/) — free community tier, multiple models
- Local Ollama — if you have a GPU (see section 7 below)

---

## 5. Verify setup

```bash
# Launch Jupyter and run the setup notebook
uv run --with jupyter jupyter lab

# Open and run: 00_setup/check_setup.ipynb
```

Or with just:
```bash
just check
```

This verifies: Python version, LLM API connection, embedding models, Qdrant vector store, MLflow, and all package imports.

---

## 6. LLM configuration

The LLM provider is configured in `configs/rag_pipeline.yaml`:

```yaml
llm:
  provider: "groq"                          # "groq" (default) or "ollama" (local)
  model: "llama-3.3-70b-versatile"          # Groq model
  temperature: 0.3
  base_url: "https://api.groq.com/openai/v1"
```

To switch providers, change the `provider`, `model`, and `base_url` fields. See section 7 for Ollama setup.

---

## 7. Fallback: Local Ollama (GPU required)

If you have a GPU and prefer local inference:

```bash
# Install Ollama
brew install ollama  # macOS
# See https://ollama.com for other platforms

# Start the server
ollama serve

# Pull a model
ollama pull qwen3.5:4b    # recommended (8 GB RAM)
ollama pull gemma3:1b      # lightweight (4 GB RAM)
```

Then update `configs/rag_pipeline.yaml`:

```yaml
llm:
  provider: "ollama"
  model: "qwen3.5:4b"
  temperature: 0.3
  base_url: "http://localhost:11434/v1"
```

No API key needed for Ollama.

---

## Quick reference

| Command | What it does |
|---------|-------------|
| `just setup` | Install Python dependencies |
| `just lab` | Launch Jupyter Lab |
| `just check` | Run setup verification |
| `just test` | Run tests |
