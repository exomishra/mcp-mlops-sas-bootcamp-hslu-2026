"""
Solutions for Block 2: Reproducibility — RAG Experiments
========================================================

Reference implementations for the three experiment TASKs in
01_reproducibility/01_rag_experiments.ipynb.

DO NOT look at these until you've tried implementing them yourself!
Use these to check your work or get unstuck.
"""

# ---------------------------------------------------------------------------
# TASK 1: Change the Prompt Template (Experiment 1)
# ---------------------------------------------------------------------------
# In the notebook cell (id: dlqhcc1qeqo), you need to replace the default
# prompt template with a more explicit, grounded one.
#
# Paste this into the NEW_PROMPT_TEMPLATE variable in the notebook:

NEW_PROMPT_TEMPLATE = (
    "You are a precise financial analyst. Answer the question ONLY based on "
    "the provided context. If the context does not contain enough information "
    "to answer, respond with 'I cannot answer based on the given context.'\n\n"
    "Be concise and cite specific figures, percentages, and dollar amounts "
    "when available. Do not make up information.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

# Then apply it:
#   import mlopsbootcamp.rag.pipeline as rag_pipeline
#   rag_pipeline._RAG_PROMPT_TEMPLATE = NEW_PROMPT_TEMPLATE


# ---------------------------------------------------------------------------
# TASK 2: Change the Embedding Model (Experiment 2)
# ---------------------------------------------------------------------------
# In the notebook cell (id: 5kx0iizs925), uncomment this line:
#
#   config.embedding.model = config.embedding.alternative
#
# That single line swaps the embedding model from all-MiniLM-L6-v2 (384 dims)
# to all-mpnet-base-v2 (768 dims). The rest of the cell handles re-indexing.


# ---------------------------------------------------------------------------
# TASK 3: Change the Chunk Size (Experiment 3)
# ---------------------------------------------------------------------------
# In the notebook cell (id: 7f2p52xvxj6), uncomment this line:
#
#   config.chunking.chunk_size = 500
#
# This reduces the chunk size from 2000 to 500 characters. The rest of the
# cell handles re-indexing with the new chunk size.
