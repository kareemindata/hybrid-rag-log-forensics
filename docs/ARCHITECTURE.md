# Architecture — Hybrid RAG Pipeline for HDFS Log Forensics

## Overview

A two-layer system that combines hybrid retrieval (sparse + dense) with LLM generation
to transform 2M unstructured HDFS log lines into structured incident analyses.

```
┌──────────────────────────────────────────────────────────────┐
│                       INPUT LAYER                            │
│  HDFS.log (2M lines) → Parser → Templates → Windows → Docs  │
└──────────────────────────┬───────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────┐
│              LAYER 1: RETRIEVAL FRAMEWORK                    │
│                                                              │
│  ┌─────────────┐    ┌──────────────────┐                     │
│  │   BM25Fast  │    │  BGE-small-v1.5  │                     │
│  │   (sparse)  │    │  fine-tuned HDFS  │                    │
│  │  pruned     │    │  FAISS index     │                     │
│  │  NL-enrich  │    │  1383 triplets   │                     │
│  │  ~1ms/q     │    │  6 epochs        │                     │
│  └──────┬──────┘    └───────┬──────────┘                     │
│         │                   │                                │
│         └───────┬───────────┘                                │
│                 │                                            │
│    ┌────────────▼─────────────┐                              │
│    │   Adaptive Weighted      │                              │
│    │   Fusion (per-type α)    │                              │
│    │   MAP = 0.3359           │                              │
│    │   +13.7% vs BM25        │                              │
│    └────────────┬─────────────┘                              │
└─────────────────┼────────────────────────────────────────────┘
                  │
┌─────────────────▼────────────────────────────────────────────┐
│              LAYER 2: LLM GENERATION                         │
│                                                              │
│  ┌─────────────────────────────────────────┐                 │
│  │  Qwen2.5-7B-Instruct (4-bit NF4)       │                 │
│  │  · Grounded window-citation prompt       │                │
│  │  · Greedy decode, rep_penalty=1.15       │                │
│  │  · max_new_tokens=512                    │                │
│  │  · Context: top-5 docs, 1800-tok budget  │                │
│  └─────────────────────┬───────────────────┘                 │
│                        │                                     │
│  ┌─────────────────────▼───────────────────┐                 │
│  │  STRUCTURED OUTPUT                       │                │
│  │  · PATTERNS                              │                │
│  │  · ROOT CAUSE                            │                │
│  │  · COMPONENTS                            │                │
│  │  · OPERATIONS                            │                │
│  │  · SUMMARY                               │                │
│  └─────────────────────────────────────────┘                 │
└──────────────────────────────────────────────────────────────┘
```

## Data Pipeline

### 1. Log Parsing (`src/parser.py`)
- Regex-based extraction: `(\d{6})\s+(\d{6})\s+(\d+)\s+(\w+)\s+([\w.$]+):\s+(.*)`
- Fields: date, time, PID, level (INFO/WARN/ERROR), component, content
- Error detection: level-based + keyword matching (error, fail, exception, timeout, refused)

### 2. Template Extraction (`src/template.py`)
- Parameterization: block IDs → `<BLK>`, IPs → `<IP>`, ports → `<PORT>`, paths → `<PATH>`
- Deterministic template IDs: `T` + MD5[:8] for consistent cross-session matching
- Operation classification: replication, serving, serving_error, allocation, deletion, verification, other

### 3. Two-Phase Windowing (`src/windowing.py`)
- **Phase 1**: Group by block ID for semantic coherence. Large block groups split into overlapping chunks (max_blk=200, step=100)
- **Phase 2**: Sliding window (size=80, step=40) over non-block lines for coverage
- **Diversity cap**: Per-operation cap (3,000) prevents replication monopoly. Minority operations get top-up to ensure representation

### 4. Document Construction (`src/document.py`)
- **Sparse representation** (BM25): template ID sequence, count tokens (`TIDxN`), component tags (`COMP_*`), operation tags (`DOMOP_*`), error flags, NL enrichment
- **Dense representation** (BGE): natural language summary with dominant component, operation, keywords, sample lines
- **NL Enrichment** (Option E): converts `dfs.DataNode$PacketResponder` → `datanode packetresponder` for BM25 matching

## Retrieval Framework

### BM25 (`src/retrieval/bm25.py`)
- Vocabulary pruning: remove terms appearing in <2 docs (noise) or >95% of docs (corpus stop-words)
- Standard BM25 scoring: k1=1.5, b=0.75
- Latency: ~1.4ms per query

### Dense Retrieval (`src/retrieval/dense.py`)
- Model: `BAAI/bge-small-en-v1.5` (33M params)
- Fine-tuned on 1,383 HDFS triplets with hard negatives (6 epochs, cosine LR, batch=4)
- FAISS IndexFlatIP for exact inner-product search
- Normalized embeddings for cosine similarity

### Adaptive Fusion (`src/retrieval/fusion.py`)
- **Weighted fusion**: `score = α * sparse_norm + (1-α) * dense_norm`
- **Per-query-type alpha calibration**: Different query types benefit from different sparse/dense balance
  - `template_pattern`: α=0.25 (dense-heavy — semantic matching excels)
  - `block_operation`: α=1.00 (sparse-only — exact template matching needed)
  - `component_level`: α=0.25 (dense-heavy)
- **RRF fallback**: Reciprocal Rank Fusion (k=60) as alternative

## Generation Layer

### LLM Configuration
- **Primary**: Qwen/Qwen2.5-7B-Instruct with 4-bit NF4 quantization (BitsAndBytes)
- **Fallback chain**: Qwen2.5-3B → Mistral-7B → Flan-T5-XL → Flan-T5-Large
- **HF Spaces**: Uses HF Inference API (no GPU required)

### Prompt Design
- **System prompt**: Expert HDFS log analyst. Only draw conclusions from provided windows. Never invent block IDs, template codes, or IPs.
- **User prompt**: Lists retrieved window IDs explicitly, provides clipped context (1800 token budget), requires structured response with citations
- **Output structure**: PATTERNS / ROOT CAUSE / COMPONENTS / OPERATIONS / SUMMARY (250-400 words)

### Faithfulness Safeguards
- **Literal guard** (30% weight): Checks that domain tokens (template IDs, block IDs, component codes) in the answer exist in the context
- **Semantic similarity** (70% weight): BGE cosine similarity between answer and context embeddings
- Combined faithfulness score: 0.878 (threshold ≥ 0.4)

## Design Decisions

### Why BM25 + Dense Hybrid (not just Dense)?
BM25 excels at exact template-ID matching (MAP 0.87 for template_pattern queries).
Dense retrieval captures semantic similarity but struggles with exact token matching.
The hybrid approach combines both strengths through adaptive alpha calibration.

### Why Per-Query-Type Alpha?
Different query types have fundamentally different matching patterns:
- Template queries need exact ID matching → BM25-heavy (α=0.25 for dense weight)
- Component/operation queries need semantic understanding → Dense-heavy
- A single global alpha leaves ~5% MAP on the table

### Why Vocabulary Pruning for BM25?
Raw HDFS logs have extreme term distributions: replication terms appear in 95%+ of documents,
while rare terms (specific block IDs) appear once. Pruning both ends improves BM25 discriminative power.

### Why NL Enrichment (Option E)?
BM25 can't match `dfs.DataNode$PacketResponder` against a natural-language query "DataNode packet response".
Converting component names to plain English words bridges this vocabulary mismatch without changing the dense model.
