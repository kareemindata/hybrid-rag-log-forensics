"""Hybrid RAG Pipeline for HDFS Log Forensics — Gradio Demo.

This is the main entry point for the Hugging Face Spaces deployment.
Runs in two modes:
  - Live mode: loads pre-built BM25/FAISS indices and runs real queries
  - Example mode: showcases pre-generated inference results from 6 SRE queries
"""

import json
import os
import pickle
from pathlib import Path

import gradio as gr
import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "data" / "artifacts"
EXAMPLES_FILE = PROJECT_ROOT / "data" / "examples" / "inference_demos.json"

# Load pre-generated examples
with open(EXAMPLES_FILE) as f:
    EXAMPLES_DATA = json.load(f)

EXAMPLE_QUERIES = EXAMPLES_DATA["queries"]
EVAL_SUMMARY = EXAMPLES_DATA["evaluation_summary"]

# Try to load live artifacts
LIVE_MODE = False
bm25_index = None
dense_docs_map = {}

if (ARTIFACTS_DIR / "bm25_index.pkl").exists():
    try:
        with open(ARTIFACTS_DIR / "bm25_index.pkl", "rb") as f:
            bm25_index = pickle.load(f)
        with open(ARTIFACTS_DIR / "dense_docs.json") as f:
            dense_docs = json.load(f)
        with open(ARTIFACTS_DIR / "doc_ids.json") as f:
            doc_ids = json.load(f)
        dense_docs_map = dict(zip(doc_ids, dense_docs))
        LIVE_MODE = True
        print(f"Live mode: loaded {len(doc_ids)} documents")
    except Exception as e:
        print(f"Could not load artifacts: {e}")

# ── HF Inference API ──────────────────────────────────────────────────────

HF_TOKEN = os.environ.get("HF_TOKEN", "")
INFERENCE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def call_inference_api(messages: list[dict], max_tokens: int = 512) -> str | None:
    """Call HF Inference API for generation."""
    try:
        import requests
        headers = {"Content-Type": "application/json"}
        if HF_TOKEN:
            headers["Authorization"] = f"Bearer {HF_TOKEN}"
        payload = {
            "inputs": messages,
            "parameters": {
                "max_new_tokens": max_tokens,
                "temperature": 0.1,
                "repetition_penalty": 1.15,
                "return_full_text": False,
            },
        }
        resp = requests.post(
            f"https://api-inference.huggingface.co/models/{INFERENCE_MODEL}",
            headers=headers, json=payload, timeout=120,
        )
        if resp.status_code == 200:
            result = resp.json()
            if isinstance(result, list) and len(result) > 0:
                return result[0].get("generated_text", "").strip()
        return None
    except Exception:
        return None


# ── Core Demo Functions ───────────────────────────────────────────────────

def get_example_names() -> list[str]:
    """Return list of example query names for dropdown."""
    return [f"{q['id']}: {q['name']}" for q in EXAMPLE_QUERIES]


def run_example_query(example_choice: str) -> tuple:
    """Run a pre-generated example query and return formatted results."""
    idx = get_example_names().index(example_choice) if example_choice in get_example_names() else 0
    q = EXAMPLE_QUERIES[idx]

    # Format retrieval comparison
    scores = q["retrieval_scores"]
    retrieval_md = format_retrieval_comparison(
        q["top_3"], scores, q["query_sparse"], q["query_dense"]
    )

    # Format generated answer
    answer_md = format_answer(q["generated_answer"], q["id"], q["name"])

    # Query info
    query_info = (
        f"**Query ID**: {q['id']}  \n"
        f"**Name**: {q['name']}  \n"
        f"**Category**: `{q['category']}`  \n\n"
        f"**Sparse Query** (BM25):  \n`{q['query_sparse']}`  \n\n"
        f"**Dense Query** (BGE):  \n*{q['query_dense']}*"
    )

    return query_info, retrieval_md, answer_md


def run_custom_query(sparse_query: str, dense_query: str) -> tuple:
    """Run a custom query (live mode or fallback)."""
    if not sparse_query.strip() and not dense_query.strip():
        return "Please enter a query.", "", ""

    if LIVE_MODE and bm25_index is not None:
        # Live BM25 retrieval
        bm25_results = bm25_index.search(sparse_query, top_k=10)
        top_3 = {"bm25": [doc_id for doc_id, _ in bm25_results[:3]]}

        retrieval_md = "### Live BM25 Retrieval Results\n\n"
        retrieval_md += "| Rank | Document ID | BM25 Score |\n|------|-------------|------------|\n"
        for rank, (doc_id, score) in enumerate(bm25_results[:10], 1):
            retrieval_md += f"| {rank} | `{doc_id}` | {score:.4f} |\n"

        # Try LLM generation via Inference API
        if bm25_results:
            context_parts = []
            for doc_id, _ in bm25_results[:5]:
                text = dense_docs_map.get(doc_id, "")
                if text:
                    short_id = f"W{doc_id[-6:]}"
                    context_parts.append(f"[{short_id}]: {text[:500]}")
            context = "\n".join(context_parts)
            window_ids = [f"W{did[-6:]}" for did, _ in bm25_results[:5]]

            messages = [
                {"role": "system", "content": "You are an expert HDFS log analyst. Only use information from the provided log windows."},
                {"role": "user", "content": f"LOG WINDOWS:\n{context}\n\nQUERY: {dense_query}\n\nProvide a structured analysis with PATTERNS, ROOT CAUSE, COMPONENTS, OPERATIONS, and SUMMARY sections."},
            ]
            answer = call_inference_api(messages)
            if answer:
                answer_md = f"### Generated Analysis (Qwen2.5-7B via Inference API)\n\n{answer}"
            else:
                answer_md = (
                    "### Generation Unavailable\n\n"
                    "HF Inference API did not return a result. "
                    "This may be due to model loading time or rate limits. "
                    "Try again in a moment, or explore the pre-generated examples."
                )
        else:
            answer_md = "No documents retrieved — generation skipped."

        query_info = f"**Mode**: Live Retrieval  \n**Sparse**: `{sparse_query}`  \n**Dense**: *{dense_query}*"
        return query_info, retrieval_md, answer_md

    else:
        # No live artifacts — suggest examples
        query_info = f"**Mode**: Example Only (no artifacts loaded)  \n**Sparse**: `{sparse_query}`"
        retrieval_md = (
            "### Live Retrieval Not Available\n\n"
            "Pre-built indices are not loaded. To enable live retrieval:\n\n"
            "1. Download HDFS.log from [Loghub-V2](https://zenodo.org/records/8275861)\n"
            "2. Run: `python scripts/build_index.py --log-path HDFS.log`\n"
            "3. Restart the app\n\n"
            "Meanwhile, explore the **pre-generated examples** in the tab above."
        )
        answer_md = ""
        return query_info, retrieval_md, answer_md


# ── Formatting Helpers ────────────────────────────────────────────────────

def format_retrieval_comparison(
    top_3: dict, scores: dict, sparse_q: str, dense_q: str
) -> str:
    """Format retrieval results as a comparison table."""
    bm25_map = scores.get("bm25_map", 0)
    dense_map = scores.get("dense_map", 0)
    hybrid_map = scores.get("hybrid_map", 0)

    # Score bars (visual)
    max_score = max(bm25_map, dense_map, hybrid_map, 0.01)

    def bar(val, mx):
        pct = int(val / mx * 20)
        return "█" * pct + "░" * (20 - pct)

    md = "### Retrieval Comparison\n\n"
    md += "| Method | MAP | Score Bar |\n|--------|-----|----------|\n"
    md += f"| BM25 (sparse) | {bm25_map:.3f} | `{bar(bm25_map, max_score)}` |\n"
    md += f"| BGE-FT (dense) | {dense_map:.3f} | `{bar(dense_map, max_score)}` |\n"
    md += f"| **Hybrid** | **{hybrid_map:.3f}** | `{bar(hybrid_map, max_score)}` |\n"

    md += "\n### Top-3 Retrieved Documents\n\n"
    md += "| Rank | BM25 | Dense (BGE-FT) | Hybrid |\n|------|------|----------------|--------|\n"
    for i in range(3):
        b = top_3.get("bm25", ["—"] * 3)[i] if i < len(top_3.get("bm25", [])) else "—"
        d = top_3.get("dense", ["—"] * 3)[i] if i < len(top_3.get("dense", [])) else "—"
        h = top_3.get("hybrid", ["—"] * 3)[i] if i < len(top_3.get("hybrid", [])) else "—"
        md += f"| {i+1} | `{b}` | `{d}` | `{h}` |\n"

    return md


def format_answer(answer: str, query_id: str, query_name: str) -> str:
    """Format the generated answer with proper markdown."""
    md = f"### Generated Analysis — {query_id}: {query_name}\n\n"
    md += f"*Model: Qwen2.5-7B-Instruct | Decode: greedy, rep_penalty=1.15*\n\n"

    # Convert **SECTION**: to ### SECTION
    formatted = answer
    for section in ["PATTERNS", "ROOT CAUSE", "COMPONENTS", "OPERATIONS", "SUMMARY"]:
        formatted = formatted.replace(f"**{section}**:", f"#### {section}\n")

    md += formatted
    return md


# ── Architecture Diagram ─────────────────────────────────────────────────

ARCHITECTURE_MD = """
## System Architecture

```
┌─────────────────────────────────────────────────┐
│                 HDFS Log Corpus                  │
│              2M lines · HDFS.log                 │
└─────────────────┬───────────────────────────────┘
                  │
          ┌───────▼────────┐
          │   Log Parser   │
          │  regex-based   │
          └───────┬────────┘
                  │
     ┌────────────▼────────────┐
     │   Template Extraction   │
     │  parameterize → T-IDs   │
     └────────────┬────────────┘
                  │
     ┌────────────▼────────────┐
     │  Two-Phase Windowing    │
     │  block-ID + sliding     │
     └────────────┬────────────┘
                  │
     ┌────────────▼────────────┐
     │  Document Construction  │
     │  sparse + dense repr.   │
     └──────┬──────────┬───────┘
            │          │
   ┌────────▼───┐  ┌───▼────────┐
   │   BM25     │  │  BGE-FT    │
   │  (sparse)  │  │  (dense)   │
   │  ~1ms/q    │  │  FAISS     │
   └────────┬───┘  └───┬────────┘
            │          │
     ┌──────▼──────────▼───────┐
     │   Adaptive Weighted     │
     │     Fusion (α/type)     │
     │  +13.7% MAP vs BM25    │
     └────────────┬────────────┘
                  │
     ┌────────────▼────────────┐
     │    Qwen2.5-7B-Instruct  │
     │  grounded prompt · 512t │
     │  window-citation        │
     └────────────┬────────────┘
                  │
     ┌────────────▼────────────┐
     │   Structured Analysis   │
     │  PATTERNS · ROOT CAUSE  │
     │  COMPONENTS · OPS       │
     │  SUMMARY                │
     └─────────────────────────┘
```

### Key Results

| Metric | Value |
|--------|-------|
| **Hybrid MAP (201 held-out queries)** | 0.3359 (+13.7% vs BM25) |
| **Statistical Significance** | p < 0.001 (paired t-test) |
| **ROUGE-L (Full RAG)** | 0.1831 |
| **Faithfulness** | 0.878 |
| **Hallucination Rate** | 12.2% |
| **BM25 Latency** | ~1.4 ms/query |
| **Dataset** | HDFS 2M lines (Loghub-V2) |
| **LLM** | Qwen2.5-7B-Instruct (4-bit NF4) |

### Retriever Comparison (201 held-out test queries)

| Method | MAP | vs BM25 |
|--------|-----|---------|
| BM25 | 0.2955 | baseline |
| BGE (base) | 0.2939 | -0.5% |
| TF-IDF-SVD | 0.3055 | +3.4% |
| SBERT | 0.2953 | -0.1% |
| **BGE-FT (hybrid)** | **0.3359** | **+13.7%** |
"""

ABOUT_MD = """
### About This System

A **five-stage hybrid dense-sparse retrieval pipeline** that turns 2M unstructured
HDFS log lines into grounded incident reports.

**Layer 1 — Retrieval Framework**
- **BM25Fast**: sparse retrieval with vocabulary pruning and NL enrichment
- **BGE-small-v1.5**: dense retrieval fine-tuned on 1,383 HDFS triplets (6 epochs)
- **Adaptive Fusion**: per-query-type alpha calibration

**Layer 2 — LLM Generation**
- **Qwen2.5-7B-Instruct** (4-bit NF4 quantization)
- Grounded window-citation prompt — prevents hallucinated identifiers
- Structured output: PATTERNS / ROOT CAUSE / COMPONENTS / OPERATIONS / SUMMARY

**Published**: IEEE ASET 2025 (related GNN work by same research group)

**Author**: [Kareem Waly](https://kareemindata.github.io) — ML Engineer & IEEE-Published AI Researcher

**Links**: [GitHub](https://github.com/kareemindata/hybrid-rag-log-forensics) ·
[Portfolio](https://kareemindata.github.io) ·
[Google Scholar](https://scholar.google.com/citations?user=3dlL87IAAAAJ)
"""


# ── Gradio UI ─────────────────────────────────────────────────────────────

CUSTOM_CSS = """
.main-title { text-align: center; margin-bottom: 0; }
.subtitle { text-align: center; color: #666; font-size: 0.9em; margin-top: 0; }
.metric-box {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white; padding: 16px; border-radius: 12px;
    text-align: center; margin: 4px;
}
.metric-box h3 { margin: 0; font-size: 1.8em; }
.metric-box p { margin: 4px 0 0 0; font-size: 0.85em; opacity: 0.9; }
"""

with gr.Blocks(
    title="Hybrid RAG — HDFS Log Forensics",
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="purple"),
) as demo:

    gr.HTML("""
        <h1 class="main-title">Hybrid RAG Pipeline for HDFS Log Forensics</h1>
        <p class="subtitle">BM25 + BGE-FT Dense Retrieval + Qwen2.5-7B Generation · +13.7% MAP vs BM25 · IEEE Research Group</p>
    """)

    # Stats strip
    with gr.Row():
        gr.HTML('<div class="metric-box"><h3>0.3359</h3><p>Hybrid MAP (held-out)</p></div>')
        gr.HTML('<div class="metric-box"><h3>+13.7%</h3><p>vs BM25 Baseline</p></div>')
        gr.HTML('<div class="metric-box"><h3>0.878</h3><p>Faithfulness Score</p></div>')
        gr.HTML('<div class="metric-box"><h3>1.4ms</h3><p>BM25 Latency</p></div>')

    with gr.Tabs():
        # Tab 1: Example Queries
        with gr.Tab("Pre-Generated Examples", id="examples"):
            gr.Markdown(
                "Explore 6 SRE queries evaluated on the full pipeline "
                "(Kaggle, Tesla P100, Qwen2.5-7B-Instruct). "
                "Each query shows the retrieval breakdown across BM25, Dense, and Hybrid methods."
            )

            example_dropdown = gr.Dropdown(
                choices=get_example_names(),
                value=get_example_names()[0],
                label="Select an SRE Query",
            )
            run_example_btn = gr.Button("Run Example", variant="primary")

            query_info_box = gr.Markdown(label="Query Details")
            retrieval_box = gr.Markdown(label="Retrieval Results")
            answer_box = gr.Markdown(label="Generated Analysis")

            run_example_btn.click(
                fn=run_example_query,
                inputs=[example_dropdown],
                outputs=[query_info_box, retrieval_box, answer_box],
            )

            # Auto-load first example
            demo.load(
                fn=lambda: run_example_query(get_example_names()[0]),
                outputs=[query_info_box, retrieval_box, answer_box],
            )

        # Tab 2: Custom Query
        with gr.Tab("Custom Query", id="custom"):
            mode_indicator = gr.Markdown(
                f"**Mode**: {'Live Retrieval (artifacts loaded)' if LIVE_MODE else 'Example Only — load artifacts for live retrieval'}"
            )

            with gr.Row():
                sparse_input = gr.Textbox(
                    label="Sparse Query (BM25)",
                    placeholder="e.g., T78fe00ce PacketResponder addStoredBlock replication",
                    lines=2,
                )
                dense_input = gr.Textbox(
                    label="Dense Query (natural language)",
                    placeholder="e.g., Find HDFS log windows showing block replication activity",
                    lines=2,
                )

            run_custom_btn = gr.Button("Search", variant="primary")

            custom_info = gr.Markdown()
            custom_retrieval = gr.Markdown()
            custom_answer = gr.Markdown()

            run_custom_btn.click(
                fn=run_custom_query,
                inputs=[sparse_input, dense_input],
                outputs=[custom_info, custom_retrieval, custom_answer],
            )

        # Tab 3: Architecture
        with gr.Tab("Architecture", id="arch"):
            gr.Markdown(ARCHITECTURE_MD)

        # Tab 4: Evaluation
        with gr.Tab("Evaluation Results", id="eval"):
            gr.Markdown("## Full Evaluation Results (201 held-out test queries)\n")

            ret = EVAL_SUMMARY["retrieval"]
            gen = EVAL_SUMMARY["generation"]
            sys_info = EVAL_SUMMARY["system"]

            gr.Markdown(f"""
### Retrieval Performance

| Metric | BM25 | Hybrid (BGE-FT) | Delta |
|--------|------|-----------------|-------|
| **MAP (201 test q)** | {ret['bm25_map_400q']} | **{ret['bge_ft_hybrid_map_400q']}** | **{ret['improvement_vs_bm25']}** |
| Significance | — | — | {ret['significance']} |

#### Per-Query-Type Breakdown

| Query Type | BM25 MAP | Hybrid MAP | Delta |
|------------|----------|------------|-------|
| template_pattern | {ret['per_type']['template_pattern']['bm25']} | {ret['per_type']['template_pattern']['hybrid']} | {ret['per_type']['template_pattern']['delta']} |
| block_operation | {ret['per_type']['block_operation']['bm25']} | {ret['per_type']['block_operation']['hybrid']} | {ret['per_type']['block_operation']['delta']} |
| component_level | {ret['per_type']['component_level']['bm25']} | {ret['per_type']['component_level']['hybrid']} | {ret['per_type']['component_level']['delta']} |

> **Note**: block_operation and component_level MAP values (~0.006, ~0.012) are near-zero for ALL
> retrieval methods. This is a dataset property (95%+ of HDFS log lines are replication events),
> not a system design failure. The +13.7% overall improvement is driven by template_pattern queries.

### Generation Quality (90-query RAG eval)

| Metric | BM25+LLM | Full RAG (Hybrid+LLM) |
|--------|----------|----------------------|
| **ROUGE-L** | {gen['bm25_llm_rouge_l']} | **{gen['full_rag_rouge_l']}** |
| **Faithfulness** | — | **{gen['full_rag_faithfulness']}** |
| **Hallucination Rate** | — | {gen['full_rag_hallucination']} |
| **Section Completeness** | — | {gen['section_completeness']} |

### System Stats

| Property | Value |
|----------|-------|
| Total windows | {sys_info['total_windows']:,} |
| Evaluation queries | {sys_info['total_queries']} |
| RAG eval queries | {sys_info['rag_eval_queries']} |
| BM25 latency | {sys_info['bm25_latency_ms']} ms |
| Total compute | {sys_info['compute_time_min']} min |
| RAM usage | {sys_info['ram_gb']} GB |
""")

        # Tab 5: About
        with gr.Tab("About", id="about"):
            gr.Markdown(ABOUT_MD)


if __name__ == "__main__":
    demo.launch()
