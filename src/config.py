"""Central configuration for the Hybrid RAG pipeline."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EXAMPLES_DIR = DATA_DIR / "examples"
ARTIFACTS_DIR = DATA_DIR / "artifacts"

# ── Dataset ────────────────────────────────────────────────────────────────
MAX_LINES = 2_000_000
MAX_BLK_LINES = 200
MIN_BLK_LINES = 1
MAX_WINDOWS = 20_000
PER_OP_CAP = 3_000

# ── Retrieval ──────────────────────────────────────────────────────────────
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_BATCH = 128

# BM25 defaults
BM25_K1 = 1.5
BM25_B = 0.75
BM25_RARE_THRESHOLD = 2
BM25_COMMON_RATIO = 0.95

# TF-IDF-SVD
TFIDF_N_COMPONENTS = 64
TFIDF_MAX_FEATURES = 5_000
TFIDF_SUBLINEAR = True

# Fusion
ALPHA_GRID_SPARSE = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
ALPHA_GRID_TEMPLATE = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
CAL_SAMPLE = 30

# ── Fine-tuning ────────────────────────────────────────────────────────────
FT_BATCH = 4
FT_EPOCHS = 6
FT_LR = 2e-5
MAX_GRAD_NORM = 0.5

# ── Query generation ──────────────────────────────────────────────────────
N_QUERIES = 400
TRAIN_SPLIT = 0.5
MIN_REL = 3
MAX_REL = 100
JACCARD_THRESHOLD = 0.3
COMP_THRESHOLD = 0.20
N_RAG_EVAL = 90

# ── LLM generation ────────────────────────────────────────────────────────
LLM_CANDIDATES = [
    {"name": "Qwen/Qwen2.5-7B-Instruct", "type": "causal", "quant": True, "size_gb": 5.0, "requires_token": False},
    {"name": "Qwen/Qwen2.5-3B-Instruct", "type": "causal", "quant": True, "size_gb": 2.5, "requires_token": False},
    {"name": "mistralai/Mistral-7B-Instruct-v0.3", "type": "causal", "quant": True, "size_gb": 5.0, "requires_token": True},
    {"name": "google/flan-t5-xl", "type": "seq2seq", "quant": False, "size_gb": 6.0, "requires_token": False},
    {"name": "google/flan-t5-large", "type": "seq2seq", "quant": False, "size_gb": 1.5, "requires_token": False},
]
CONTEXT_BUDGET = 1800
MAX_NEW_TOKENS_CAUSAL = 512
MAX_NEW_TOKENS_SEQ2SEQ = 256

# ── HF Inference API (for Spaces deployment) ──────────────────────────────
HF_INFERENCE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
HF_INFERENCE_TIMEOUT = 120
