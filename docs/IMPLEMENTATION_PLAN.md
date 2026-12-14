# Implementation Plan — Hybrid RAG Pipeline for Log Forensics

## Overview

A production-grade Hybrid Dense-Sparse Retrieval + RAG pipeline for HDFS log forensics,
extracted from the research notebook (`hdfsragfinal.ipynb`) into a clean, modular,
deployable system with a Gradio demo on Hugging Face Spaces.

## Architecture

```
Layer 1 — RETRIEVAL FRAMEWORK
  BM25Fast      (sparse, pruned vocabulary, NL-enriched)
  BGE-small-v1.5 (dense, fine-tuned on HDFS triplets)
  Fusion        Adaptive weighted per-query-type alpha + RRF fallback

Layer 2 — LLM GENERATION
  Qwen2.5-7B-Instruct (4-bit NF4 on GPU / HF Inference API on Spaces)
  Grounded prompt — window-citation, no hallucinated identifiers
  Structured output: PATTERNS / ROOT CAUSE / COMPONENTS / OPERATIONS / SUMMARY
```

## Key Results (from notebook)

| Method | MAP (201 test q) | vs BM25 |
|--------|----------|---------|
| BM25 | 0.2955 | baseline |
| BGE (base) | 0.2939 | -0.5% |
| TF-IDF-SVD | 0.3055 | +3.4% |
| **Hybrid BGE-FT** | **0.3359** | **+13.7%** |

- Full RAG ROUGE-L: 0.1831 (vs BM25+LLM 0.1693)
- Faithfulness: 0.878 (BGE semantic + literal guard)
- Hallucination rate: 0.122
- Statistical significance: p < 0.001 (paired t-test)

## Execution Plan

### STEP 1 — Audit (DONE)
- Read `hdfsragfinal.ipynb` (58 cells, HDFS-only)
- Identified: BM25 + BGE + SBERT + TF-IDF-SVD retrievers, Qwen2.5-7B generation
- No existing repo structure — building from scratch

### STEP 2 — Repository Structure
```
hybrid-rag-log-forensics/
├── app.py                          # Gradio demo (HF Space entry)
├── requirements.txt                # Production dependencies
├── README.md                       # Project README
├── docs/
│   ├── IMPLEMENTATION_PLAN.md      # This file
│   ├── ARCHITECTURE.md             # System architecture deep-dive
│   ├── EVALUATION.md               # Full evaluation results & analysis
│   └── DEPLOYMENT.md               # HF Space deployment guide
├── src/
│   ├── __init__.py
│   ├── config.py                   # Configuration constants
│   ├── parser.py                   # HDFS log parsing (regex-based)
│   ├── template.py                 # Template extraction & classification
│   ├── windowing.py                # Two-phase window construction
│   ├── document.py                 # Document building (sparse + dense)
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── bm25.py                 # BM25 with vocabulary pruning
│   │   ├── dense.py                # BGE/SBERT dense retrieval + FAISS
│   │   ├── fusion.py               # Weighted fusion + RRF
│   │   └── tfidf_svd.py            # TF-IDF-SVD baseline
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── llm.py                  # LLM loading + generation
│   │   └── prompts.py              # Structured prompt templates
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py              # MAP, MRR, NDCG, P@k, R@k, ROUGE
│   │   └── faithfulness.py         # Hallucination detection
│   └── pipeline.py                 # End-to-end RAG pipeline
├── scripts/
│   ├── build_index.py              # Build indices from raw HDFS logs
│   └── run_evaluation.py           # Full evaluation harness
├── data/
│   └── examples/
│       └── inference_demos.json    # Pre-generated SRE query results
├── notebooks/
│   └── hdfs_rag_pipeline.ipynb     # Reference notebook (original)
└── .gitignore
```

### STEP 3 — Core Implementation
Extract and modularize from notebook:
- `parser.py` — HDFS regex parser (Cell 10)
- `template.py` — Template extraction + operation classification (Cell 12)
- `windowing.py` — Two-phase block-ID + sliding window (Cell 14)
- `document.py` — Sparse/dense document construction with NL enrichment (Cell 16)
- `retrieval/bm25.py` — BM25 with vocabulary pruning (Cell 22)
- `retrieval/dense.py` — BGE/SBERT with FAISS indexing (Cell 26)
- `retrieval/fusion.py` — Adaptive weighted + RRF fusion (Cell 20)
- `generation/llm.py` — Multi-candidate LLM loading (Cell 34)
- `generation/prompts.py` — Grounded window-citation prompts (Cell 37-38)
- `evaluation/metrics.py` — All retrieval + generation metrics (Cell 20, 40-41)
- `pipeline.py` — End-to-end orchestration

### STEP 4 — Gradio Demo App
- Dual-mode: live retrieval + pre-generated examples
- Query input (sparse + dense or natural language)
- Retrieval breakdown: BM25 vs Dense vs Hybrid scores with visual bars
- LLM-generated analysis with section structure
- Architecture diagram in sidebar
- 6 pre-loaded SRE example queries

### STEP 5 — HF Space Deployment Strategy
- **CPU-only** free tier target
- BM25 runs live on CPU (~1.4ms/query)
- Dense retrieval: pre-computed FAISS index loaded at startup
- LLM generation: HF Inference API (Qwen2.5-7B-Instruct) — free, no GPU needed
- Fallback: pre-generated example answers if API unavailable
- Artifact size budget: <500MB (index + embeddings + documents)

### STEP 6 — Documentation
- README.md: overview, results, quick start, architecture diagram
- ARCHITECTURE.md: layer-by-layer system design, data flow, design decisions
- EVALUATION.md: full metrics tables, per-query-type breakdown, ablation, robustness
- DEPLOYMENT.md: HF Space setup, artifact generation, environment variables

### STEP 7 — Testing
- Verify Gradio app launches locally
- Test all 6 SRE example queries
- Validate retrieval score displays
- Check responsive layout

### STEP 8 — GitHub Readiness
- Clean .gitignore (no data artifacts, no checkpoints)
- Structured commit history
- License file
- Final README polish

## Design Decisions

1. **Why HF Inference API for generation?**
   Qwen2.5-7B requires ~5GB VRAM. Free HF Spaces are CPU-only (16GB RAM).
   The Inference API runs the model on HF infrastructure for free.

2. **Why pre-generated examples?**
   Insurance against API rate limits / downtime. The 6 SRE queries from the
   notebook showcase the full system capability.

3. **Why not include raw HDFS.log?**
   The file is ~1.5GB (2M lines). Too large for a git repo.
   Instead, we provide `scripts/build_index.py` that generates all artifacts
   from the raw log file, plus pre-built compact indices for the demo.

4. **Modular src/ structure vs monolithic notebook**
   The notebook is optimized for experimentation. The src/ structure is
   optimized for maintainability, testing, and deployment.
