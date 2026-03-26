# MCP, MLOps & Agents Bootcamp — HSLU 2026
# Run `just` to see all available commands

# Default: show help
default:
    @just --list

# Install Python dependencies
setup:
    uv venv
    uv sync

# Launch Jupyter Lab
lab:
    uv run --with jupyter jupyter lab

# Run setup verification notebook
check:
    uv run --with jupyter jupyter execute 00_setup/check_setup.ipynb

# Run tests
test:
    uv run pytest

# ── Slides (instructor only) ─────────────────────────────────

# Start all slide servers + open home page
slides:
    cd slides && ./start.sh

# Stop all slide servers
slides-stop:
    cd slides && ./start.sh stop

# Install npm dependencies for all slide decks
slides-install:
    #!/bin/bash
    for d in slides/block*/; do \
        echo "Installing $(basename $d)..." && \
        cd "$d" && npm install --silent 2>&1 | tail -1 && \
        cd - > /dev/null; \
    done

# Build all slide decks (verify no errors)
slides-build:
    #!/bin/bash
    for d in slides/block*/; do \
        echo -n "$(basename $d): " && \
        cd "$d" && npx vite build 2>&1 | tail -1 && \
        cd - > /dev/null; \
    done
