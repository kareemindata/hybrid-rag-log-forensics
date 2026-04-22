#!/usr/bin/env python3
"""Build BM25 + FAISS indices from raw HDFS log file.

Usage:
    python scripts/build_index.py --log-path /path/to/HDFS.log --output-dir data/artifacts

This script processes the raw HDFS.log file and produces:
  - bm25_index.pkl      : serialized BM25 inverted index
  - faiss_index.bin      : FAISS flat inner-product index
  - doc_ids.json         : ordered document IDs
  - sparse_docs.json     : BM25-optimized document texts
  - dense_docs.json      : natural-language document texts
  - doc_meta.json        : document metadata
  - config.json          : build configuration snapshot
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.parser import parse_hdfs_logs
from src.template import extract_templates
from src.windowing import build_windows
from src.document import build_docs
from src.retrieval.bm25 import BM25Index
from src.config import (
    MAX_LINES, MAX_BLK_LINES, MIN_BLK_LINES, MAX_WINDOWS, PER_OP_CAP,
    BM25_K1, BM25_B, BM25_RARE_THRESHOLD, BM25_COMMON_RATIO,
    DENSE_MODEL, DENSE_BATCH,
)


def main():
    parser = argparse.ArgumentParser(description="Build RAG indices from HDFS logs")
    parser.add_argument("--log-path", required=True, help="Path to HDFS.log")
    parser.add_argument("--output-dir", default="data/artifacts", help="Output directory")
    parser.add_argument("--max-lines", type=int, default=MAX_LINES)
    parser.add_argument("--skip-dense", action="store_true", help="Skip dense index (no GPU)")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Step 1: Parse logs
    print(f"[1/5] Parsing {args.log_path} (max {args.max_lines:,} lines)...")
    t0 = time.time()
    lines = parse_hdfs_logs(args.log_path, args.max_lines)
    print(f"  Parsed {len(lines):,} lines in {time.time()-t0:.1f}s")

    # Step 2: Extract templates
    print("[2/5] Extracting templates...")
    t0 = time.time()
    _tmap, template_lookup, tid_to_op = extract_templates(lines)
    print(f"  Found {len(template_lookup)} unique templates in {time.time()-t0:.1f}s")

    # Step 3: Build windows
    print("[3/5] Building windows...")
    t0 = time.time()
    windows = build_windows(
        lines, tid_to_op,
        min_blk=MIN_BLK_LINES, max_blk=MAX_BLK_LINES,
        total_cap=MAX_WINDOWS, per_op_cap=PER_OP_CAP,
    )
    print(f"  Built {len(windows):,} windows in {time.time()-t0:.1f}s")

    # Free raw lines
    del lines

    # Step 4: Build documents
    print("[4/5] Building documents...")
    t0 = time.time()
    sparse_docs, dense_docs, doc_ids, doc_meta = build_docs(windows)
    print(f"  Built {len(doc_ids):,} documents in {time.time()-t0:.1f}s")

    # Save document data
    with open(out / "doc_ids.json", "w") as f:
        json.dump(doc_ids, f)
    with open(out / "sparse_docs.json", "w") as f:
        json.dump(sparse_docs, f)
    with open(out / "dense_docs.json", "w") as f:
        json.dump(dense_docs, f)

    # Serialize metadata (convert frozensets for JSON)
    meta_serializable = []
    for m in doc_meta:
        ms = {k: v for k, v in m.items() if k != "template_set_frozen"}
        ms["template_set"] = list(m.get("template_set_frozen", set()))
        meta_serializable.append(ms)
    with open(out / "doc_meta.json", "w") as f:
        json.dump(meta_serializable, f)

    # Step 5a: Build BM25 index
    print("[5/5] Building BM25 index...")
    t0 = time.time()
    bm25 = BM25Index(k1=BM25_K1, b=BM25_B)
    bm25.build(sparse_docs, doc_ids, BM25_RARE_THRESHOLD, BM25_COMMON_RATIO)
    with open(out / "bm25_index.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"  BM25 index built in {time.time()-t0:.1f}s")
    print(f"  Vocab: {bm25.vocab_stats}")

    # Step 5b: Build dense index (optional)
    if not args.skip_dense:
        try:
            from src.retrieval.dense import DenseRetriever
            print(f"  Building dense index ({DENSE_MODEL})...")
            t0 = time.time()
            dense = DenseRetriever(DENSE_MODEL, batch_size=DENSE_BATCH)
            dense.build_index(dense_docs, doc_ids)
            np.save(out / "dense_embeddings.npy", dense.embeddings)
            print(f"  Dense index built in {time.time()-t0:.1f}s")
        except ImportError as e:
            print(f"  Skipping dense index: {e}")
    else:
        print("  Skipping dense index (--skip-dense)")

    # Save config snapshot
    config = {
        "max_lines": args.max_lines,
        "n_windows": len(windows),
        "n_documents": len(doc_ids),
        "n_templates": len(template_lookup),
        "dense_model": DENSE_MODEL,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
    }
    with open(out / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nArtifacts saved to {out}/")
    print("Files:", [p.name for p in out.iterdir()])


if __name__ == "__main__":
    main()
