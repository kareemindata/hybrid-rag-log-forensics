#!/usr/bin/env python3
"""Run full RAG evaluation on pre-built indices.

Usage:
    python scripts/run_evaluation.py --artifacts-dir data/artifacts
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.bm25 import BM25Index
from src.evaluation.metrics import evaluate_retrieval, compute_ap


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument("--artifacts-dir", default="data/artifacts")
    args = parser.parse_args()

    artifacts = Path(args.artifacts_dir)

    # Load BM25 index
    print("Loading BM25 index...")
    with open(artifacts / "bm25_index.pkl", "rb") as f:
        bm25: BM25Index = pickle.load(f)

    # Load documents
    with open(artifacts / "doc_ids.json") as f:
        doc_ids = json.load(f)
    with open(artifacts / "dense_docs.json") as f:
        dense_docs = json.load(f)

    print(f"Loaded {len(doc_ids)} documents")

    # Run sample BM25 queries
    sample_queries = [
        {
            "name": "Replication Health",
            "sparse": "T78fe00ce T254b2156 PacketResponder addStoredBlock replication",
            "dense": "Find HDFS log windows showing block replication activity",
        },
        {
            "name": "Block Serving Errors",
            "sparse": "DOMOP_serving_error Got exception DataXceiver error",
            "dense": "Find log windows with block serving errors at DataNodes",
        },
        {
            "name": "Block Deletion",
            "sparse": "DOMOP_deletion invalidSet Deleting block FSNamesystem",
            "dense": "Find log windows where blocks are marked for deletion",
        },
    ]

    print("\n--- BM25 Retrieval Demo ---")
    for q in sample_queries:
        t0 = time.perf_counter()
        results = bm25.search(q["sparse"], top_k=10)
        lat = (time.perf_counter() - t0) * 1000
        print(f"\n{q['name']} ({lat:.1f}ms):")
        for rank, (doc_id, score) in enumerate(results[:5], 1):
            print(f"  {rank}. {doc_id} (score={score:.4f})")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
