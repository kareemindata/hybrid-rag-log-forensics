# Deployment Guide — Hybrid RAG Pipeline for HDFS Log Forensics

## Hugging Face Spaces Deployment

### Prerequisites
- Hugging Face account with write access to the target Space
- `huggingface-cli` installed (`pip install huggingface_hub[cli]`)
- (Optional) `HF_TOKEN` for Inference API generation

### Option 1: Push to HF Space

```bash
# Login to HF
huggingface-cli login

# Create Space (if new)
huggingface-cli repo create hybrid-rag-log-forensics --type space --space-sdk gradio

# Clone and push
git clone https://huggingface.co/spaces/YOUR_USERNAME/hybrid-rag-log-forensics
cp -r app.py requirements.txt src/ data/examples/ hybrid-rag-log-forensics/
cd hybrid-rag-log-forensics
git add -A && git commit -m "Deploy Hybrid RAG demo"
git push
```

### Option 2: Use HF Space SDK

```python
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path=".",
    repo_id="YOUR_USERNAME/hybrid-rag-log-forensics",
    repo_type="space",
    ignore_patterns=["data/artifacts/*", "*.pkl", "*.npy", "notebooks/*", ".git/*"],
)
```

### Environment Variables

Set these in your Space settings (Settings → Variables and Secrets):

| Variable | Required | Description |
|----------|----------|-------------|
| `HF_TOKEN` | Optional | Enables Inference API generation with Qwen2.5-7B |

### Space Configuration

The Space runs on the **free CPU tier** (16GB RAM). The demo works in two modes:

1. **Example mode** (default): Shows pre-generated inference results from 6 SRE queries
2. **Live mode**: If artifacts are uploaded, runs real BM25 retrieval + Inference API generation

### Files Required for Deployment

```
app.py                          # Gradio app (entry point)
requirements.txt                # Dependencies
src/                            # Pipeline code
data/examples/
    inference_demos.json        # Pre-generated example results
```

### Optional: Enable Live Retrieval

To enable live BM25 retrieval on the Space:

1. Build artifacts locally:
   ```bash
   python scripts/build_index.py --log-path HDFS.log --output-dir data/artifacts --skip-dense
   ```

2. Upload artifacts to the Space:
   ```bash
   huggingface-cli upload YOUR_USERNAME/hybrid-rag-log-forensics data/artifacts/ data/artifacts/
   ```

   Required files in `data/artifacts/`:
   - `bm25_index.pkl` (~50MB)
   - `doc_ids.json` (~1MB)
   - `dense_docs.json` (~20MB)

## Local Development

### Setup

```bash
# Clone the repo
git clone https://github.com/kareemindata/hybrid-rag-log-forensics.git
cd hybrid-rag-log-forensics

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

### Run the Demo Locally

```bash
# Example mode (no artifacts needed)
python app.py

# With live retrieval (requires building artifacts first)
python scripts/build_index.py --log-path /path/to/HDFS.log
python app.py
```

The app launches at `http://localhost:7860`.

### Building Artifacts from Raw Logs

1. Download HDFS.log from [Loghub-V2 on Zenodo](https://zenodo.org/records/8275861)
2. Run the build script:
   ```bash
   python scripts/build_index.py --log-path HDFS.log --output-dir data/artifacts
   ```
   This takes ~2 minutes on a modern CPU and produces:
   - `bm25_index.pkl` — serialized BM25 inverted index
   - `faiss_index.bin` — FAISS dense index (if sentence-transformers available)
   - `dense_embeddings.npy` — pre-computed BGE embeddings
   - `doc_ids.json`, `sparse_docs.json`, `dense_docs.json`, `doc_meta.json`

### Running Full Evaluation

Requires pre-built artifacts + the original notebook for query generation:

```bash
python scripts/run_evaluation.py --artifacts-dir data/artifacts
```

## Troubleshooting

### "No artifacts loaded" in Custom Query tab
The demo needs pre-built indices for live retrieval. Either:
- Use the **Pre-Generated Examples** tab (always available)
- Build artifacts with `scripts/build_index.py`

### Inference API returns no result
- Check `HF_TOKEN` is set correctly
- The model may be loading (cold start ~30s). Try again after a minute.
- Free tier has rate limits — wait and retry

### Out of memory on HF Space
- The free tier has 16GB RAM. BM25 index + documents should fit within ~2GB.
- If using dense embeddings, ensure they're float16 to halve memory.
