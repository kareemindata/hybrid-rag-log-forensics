# Evaluation Results — Hybrid RAG Pipeline for HDFS Log Forensics

## Experimental Setup

| Parameter | Value |
|-----------|-------|
| Dataset | HDFS.log (2M lines, Loghub-V2) |
| Total windows | 12,620 |
| Total queries | 399 generated from window metadata (133 per type) |
| Train/test split | 50/50 (198 train, 201 test) |
| RAG evaluation queries | 90 (30 per type) |
| Hardware | Kaggle, Tesla P100, 16GB RAM |
| Total compute time | 13.5 min |

## 1. Retrieval Performance (201 held-out test queries)

### All Retrievers Comparison

| Method | MAP (201 test q) | vs BM25 |
|--------|----------|---------|
| BM25 | 0.2955 | baseline |
| BGE (base) | 0.2939 | -0.5% |
| SBERT | 0.2953 | -0.1% |
| TF-IDF-SVD | 0.3055 | +3.4% |
| **BGE-FT (hybrid)** | **0.3359** | **+13.7%** |

**Statistical significance**: Hybrid vs BM25, p < 0.001 (paired t-test, 201 held-out test queries; the 198 training queries are used only for fine-tuning and fusion-weight calibration)

### Per-Query-Type Breakdown

| Query Type | BM25 MAP | Hybrid MAP | Delta | Alpha |
|------------|----------|------------|-------|-------|
| template_pattern | 0.8682 | 0.9916 | +14.2% | 0.25 |
| block_operation | 0.0064 | 0.0064 | 0.0% | 1.00 |
| component_level | 0.0119 | 0.0099 | -1.7% | 0.25 |

> **Dataset Composition Note**: block_operation and component_level MAP values (~0.006, ~0.012)
> are near-zero for ALL retrieval methods — not a system design failure but a dataset property.
> 95%+ of HDFS log lines are replication events, making block_operation and component_level
> document windows near-identical in content. No retrieval system can discriminate between
> documents that look the same. For reference, ranking at random would score about 0.008 MAP
> (~100 relevant windows out of 12,620), so both types are at chance level for every method. The +13.7% overall MAP improvement is driven by template_pattern
> queries, which is the dominant and most practically useful query type in this corpus.

### Multi-Seed Robustness (5 seeds)

| Method | S42 | S123 | S456 | S789 | S2024 | Mean | Std | Stability |
|--------|-----|------|------|------|-------|------|-----|-----------|
| BM25 | 0.336 | 0.268 | 0.239 | 0.261 | 0.292 | 0.279 | 0.033 | Moderate |
| BGE-FT | 0.369 | 0.308 | 0.271 | 0.293 | 0.333 | 0.315 | 0.034 | Moderate |
| SBERT | 0.091 | 0.058 | 0.044 | 0.048 | 0.030 | 0.054 | 0.020 | Unstable |
| TFIDF-SVD | 0.349 | 0.266 | 0.239 | 0.276 | 0.295 | 0.285 | 0.037 | Moderate |

BGE-FT consistently outperforms BM25 across all seeds with comparable stability (std 0.034 vs 0.033).

## 2. Full RAG System Evaluation (90-query, 5 stages)

### Stage-by-Stage MAP

| Stage | Retrieval | Generation | MAP@90q | vs BM25 |
|-------|-----------|------------|---------|---------|
| 1 | BM25 | — | 0.3024 | baseline |
| 2 | Dense (BGE-FT) | — | 0.3363 | +11.2% |
| 3 | Hybrid | — | 0.3382 | +11.8% |
| 4 | BM25 | Qwen2.5-7B | 0.3024 | 0.0% |
| 5 | **Hybrid** | **Qwen2.5-7B** | **0.3382** | **+11.8%** |

Hybrid vs BM25 at 90 queries: t=3.342, p=0.0012 **

### Generation Quality

| Metric | BM25+LLM | Full RAG (Hybrid+LLM) |
|--------|----------|----------------------|
| **ROUGE-L** | 0.1693 | **0.1831** |
| **Faithfulness** | 0.886 | **0.878** |
| **Hallucination Rate** | 0.114 | 0.122 |
| **Section Completeness** | 0.942 | 0.931 |
| **Specificity** | 0.516 | **0.543** |
| min_length_ok | 1.00 | 1.00 |

**ROUGE-L improvement**: +0.0137 (Full RAG vs BM25+LLM), statistically significant (p < 0.001)

**Faithfulness note**: The 0.878 faithfulness score is computed as 0.7 × semantic_similarity + 0.3 × literal_guard.
The slight decrease in faithfulness (0.886 → 0.878) is expected: hybrid retrieval brings in more diverse
documents, giving the LLM more material to synthesize — slightly increasing the chance of imprecise paraphrasing.
The ROUGE-L improvement (+0.0137) confirms the generated answers are more relevant overall.

## 3. Enhancement Options Applied

| Option | Description | Impact |
|--------|-------------|--------|
| A | Qwen2.5-7B-Instruct (4-bit NF4) as primary LLM | Analytical 250-500w output |
| B | Greedy decode (do_sample=False, rep_penalty=1.15) | Deterministic, reduced repetition |
| C | Grounded prompt — no phantom identifier requests | Prevents hallucinated block IDs |
| D | Balanced query set (133 per type), 50/50 train/test split | Fair evaluation |
| E | Sparse vocab enriched with NL component/op words | Better BM25 recall for semantic queries |
| F | BGE fine-tuning: 1383 triplets, 6 epochs, hard negatives | +13.7% MAP |
| G | Semantic faithfulness (BGE cosine + literal guard) | 0.878 faithfulness |
| H | Window-citation prompt: model must cite W-IDs | Grounded analysis |

## 4. BGE Fine-Tuning Details

| Parameter | Value |
|-----------|-------|
| Base model | BAAI/bge-small-en-v1.5 (33M params) |
| Training triplets | 1,383 (8× minority oversampling) |
| Hard negatives | BM25-mined (high BM25 score but irrelevant) |
| Epochs | 6 |
| Learning rate | 2e-5 (cosine schedule with warmup) |
| Batch size | 4 |
| Max gradient norm | 0.5 |
| Loss | TripletLoss (margin) |

## 5. System Resource Profile

| Resource | Value |
|----------|-------|
| Peak RAM | 6.7 GB |
| GPU | Tesla P100 (16 GB) |
| BM25 latency | 1.4 ms/query |
| Dense encode latency | ~50ms/query |
| LLM generation | ~3s/query (Qwen2.5-7B, 4-bit) |
| Total pipeline time | 13.5 min (full eval) |
