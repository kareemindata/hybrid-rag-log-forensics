# Hybrid RAG Pipeline for HDFS Log Forensics

A five-stage hybrid dense-sparse retrieval pipeline that turns **2M unstructured HDFS log lines** into **grounded incident reports** using BM25 + fine-tuned BGE + Qwen2.5-7B generation.

<p align="center">
  <img src="https://img.shields.io/badge/MAP-0.3359_(+13.7%25_vs_BM25)-10b981?style=flat-square" alt="MAP">
  <img src="https://img.shields.io/badge/Faithfulness-0.878-3b82f6?style=flat-square" alt="Faithfulness">
  <img src="https://img.shields.io/badge/ROUGE--L-0.1831-8b5cf6?style=flat-square" alt="ROUGE-L">
  <img src="https://img.shields.io/badge/BM25_Latency-1.4ms-f59e0b?style=flat-square" alt="Latency">
  <img src="https://img.shields.io/badge/Significance-p<0.001-ef4444?style=flat-square" alt="p-value">
</p>

<p align="center">
  <a href="https://kareem-khaled-hybrid-rag-log-forensics.hf.space">Live Demo</a> &middot;
  <a href="docs/ARCHITECTURE.md">Architecture</a> &middot;
  <a href="docs/EVALUATION.md">Evaluation</a> &middot;
  <a href="docs/DEPLOYMENT.md">Deployment</a>
</p>

---

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="Hybrid RAG Pipeline Architecture" width="900">
</p>

## Results

### Retrieval Method Comparison (201 held-out test queries)

<p align="center">
  <img src="assets/retrieval_comparison.png" alt="Retrieval Method Comparison" width="800">
</p>

| Method | MAP | vs BM25 |
|--------|-----|---------|
| BM25 | 0.2955 | baseline |
| BGE (base) | 0.2939 | -0.5% |
| TF-IDF-SVD | 0.3055 | +3.4% |
| **Hybrid BGE-FT** | **0.3359** | **+13.7%** (p < 0.001) |

> **Evaluation protocol.** 399 queries were generated from window metadata (133 per type) and split 198 train / 201 test. Training queries were used only for BGE fine-tuning and fusion-weight calibration; every MAP value above is on the **201 held-out test queries**. The gain comes from `template_pattern` queries; `block_operation` and `component_level` sit at the random-ranking level (≈0.008, with ~100 relevant out of 12,620 windows) for every method. Write-up: [what the significance test does and does not show](https://kareemindata.github.io/writing/rag-significance.html).

### Per-Query-Type Breakdown

<p align="center">
  <img src="assets/per_query_type.png" alt="Per-Query-Type MAP Breakdown" width="750">
</p>

### 5-Stage RAG Pipeline Evaluation

<p align="center">
  <img src="assets/rag_stages.png" alt="5-Stage RAG Pipeline Evaluation" width="800">
</p>

### Generation Quality: BM25+LLM vs Full RAG

<p align="center">
  <img src="assets/generation_quality.png" alt="Generation Quality Comparison" width="750">
</p>

| Metric | BM25+LLM | Full RAG |
|--------|----------|----------|
| ROUGE-L | 0.1693 | **0.1831** |
| Faithfulness | 0.886 | 0.878 |
| Specificity | 0.516 | **0.543** |
| Section Completeness | 0.942 | 0.931 |

### Multi-Seed Robustness

<p align="center">
  <img src="assets/multi_seed.png" alt="Multi-Seed Robustness" width="800">
</p>

BGE-FT consistently outperforms BM25 across all 5 random seeds (paired t-test p < 0.001).

---

## Quick Start

```bash
# Clone
git clone https://github.com/kareemindata/hybrid-rag-log-forensics.git
cd hybrid-rag-log-forensics

# Install
pip install -r requirements.txt

# Run demo (example mode — no data needed)
python app.py
```

### Build Indices from Raw Logs

```bash
# Download HDFS.log from Loghub-V2 (https://zenodo.org/records/8275861)
python scripts/build_index.py --log-path HDFS.log --output-dir data/artifacts

# Run demo with live retrieval
python app.py
```

## Project Structure

```
├── app.py                    # Gradio demo (HF Space entry point)
├── requirements.txt
├── src/
│   ├── config.py             # Configuration constants
│   ├── parser.py             # HDFS log parsing
│   ├── template.py           # Template extraction & classification
│   ├── windowing.py          # Two-phase window construction
│   ├── document.py           # Sparse + dense document building
│   ├── pipeline.py           # End-to-end RAG orchestration
│   ├── retrieval/
│   │   ├── bm25.py           # BM25 with vocabulary pruning
│   │   ├── dense.py          # BGE/SBERT + FAISS
│   │   ├── fusion.py         # Weighted fusion + RRF
│   │   └── tfidf_svd.py      # TF-IDF-SVD baseline
│   ├── generation/
│   │   ├── llm.py            # LLM generation (local + Inference API)
│   │   └── prompts.py        # Structured prompt templates
│   └── evaluation/
│       ├── metrics.py         # MAP, MRR, NDCG, P@k, R@k, ROUGE
│       └── faithfulness.py    # Hallucination detection
├── scripts/
│   ├── build_index.py        # Build indices from raw HDFS logs
│   ├── run_evaluation.py     # Run full evaluation
│   └── gen_charts.py         # Generate README charts
├── assets/                   # Architecture diagram & evaluation charts
├── data/examples/
│   └── inference_demos.json  # Pre-generated SRE query results
├── docs/
│   ├── ARCHITECTURE.md       # System design deep-dive
│   ├── EVALUATION.md         # Full metrics & analysis
│   ├── DEPLOYMENT.md         # HF Space deployment guide
│   └── IMPLEMENTATION_PLAN.md
└── notebooks/                # Reference notebook
```

## Key Design Decisions

- **Hybrid retrieval** — BM25 excels at exact template-ID matching; BGE captures semantic similarity. Adaptive per-query-type alpha calibration combines both strengths.
- **Vocabulary pruning** — Removes noise (hapax legomena) and corpus stop-words (terms in >95% of docs) from BM25, improving discriminative power.
- **NL enrichment** — Converts component names (`dfs.DataNode$PacketResponder`) to plain English (`datanode packetresponder`) for better BM25 recall on natural-language queries.
- **Grounded generation** — Window-citation prompt prevents hallucinated block IDs and template codes. Literal guard catches fabricated domain tokens.
- **Per-query-type fusion** — template_pattern queries use dense-heavy alpha (0.25); block_operation uses sparse-only (1.0). A single global alpha leaves ~5% MAP on the table.

## Dataset

HDFS log data from [Loghub-V2](https://zenodo.org/records/8275861) — 2M lines of production Hadoop Distributed File System logs with structured fields (timestamp, PID, level, component, content).

## Tech Stack

```
Retrieval    BM25, FAISS, sentence-transformers (BGE-small-v1.5, all-MiniLM-L6-v2)
Generation   Qwen2.5-7B-Instruct (4-bit NF4) / HF Inference API
Evaluation   ROUGE, MAP, MRR, NDCG, faithfulness (semantic + literal guard)
Framework    PyTorch, scikit-learn, Gradio
Data         HDFS.log (Loghub-V2), 15K+ document windows
```

## Author

**Kareem Waly** — ML Engineer & IEEE-Published AI Researcher

[Portfolio](https://kareemindata.github.io) · [Google Scholar](https://scholar.google.com/citations?user=3dlL87IAAAAJ) · [LinkedIn](https://linkedin.com/in/kareemindata) · [Hugging Face](https://huggingface.co/kareem-khaled)
