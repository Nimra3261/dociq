"""Measure DOCIQ's retrieval quality against a golden set.

Retrieval is the half of RAG that decides whether an answer is possible at all
— if the right chunk never reaches the model, no amount of prompting recovers
it. This script scores retrieval on its own, with no API calls and no cost.

Metrics
-------
hit@1   fraction of questions whose top result is the right document
hit@3   fraction where the right document appears in the top 3
MRR     mean reciprocal rank — 1.0 if always first, 0.5 if always second, ...

Usage
-----
    python eval/eval_retrieval.py
    python eval/eval_retrieval.py --top-k 5 --min-hit3 0.9

Exits non-zero if hit@3 falls below the threshold, so CI can gate on it.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Must be set before chromadb is imported — its telemetry client is built at
# import time and some versions ship a posthog-incompatible call signature that
# spams stderr on every operation.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))


def build_index(corpus, chunk_size, overlap):
    """Index the corpus in a throwaway Chroma collection."""
    import chromadb
    from chromadb.config import Settings
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    from chunking import chunk_text

    tmp = tempfile.mkdtemp(prefix="dociq-eval-")
    client = chromadb.PersistentClient(
        path=tmp, settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(
        name="eval",
        embedding_function=SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        ),
        metadata={"hnsw:space": "cosine"},
    )

    ids, docs, metas = [], [], []
    for entry in corpus:
        for i, chunk in enumerate(
            chunk_text(entry["text"], size=chunk_size, overlap=overlap)
        ):
            ids.append(f"{entry['id']}_{i}")
            docs.append(chunk)
            metas.append({"doc_id": entry["id"]})

    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection, tmp, len(ids)


def evaluate(collection, cases, top_k):
    results = []
    for case in cases:
        hits = collection.query(
            query_texts=[case["question"]],
            n_results=top_k,
            include=["metadatas"],
        )
        ranked = [m["doc_id"] for m in hits["metadatas"][0]]

        rank = None
        if case["expect_doc"] in ranked:
            rank = ranked.index(case["expect_doc"]) + 1

        results.append({**case, "ranked": ranked, "rank": rank})
    return results


def main_cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=60)
    parser.add_argument("--overlap", type=int, default=15)
    parser.add_argument(
        "--min-hit3",
        type=float,
        default=0.8,
        help="Fail (exit 1) if hit@3 drops below this.",
    )
    args = parser.parse_args()

    golden = json.loads((Path(__file__).parent / "golden_set.json").read_text())
    cases = golden["cases"]

    collection, tmpdir, n_chunks = build_index(
        golden["corpus"], args.chunk_size, args.overlap
    )
    try:
        results = evaluate(collection, cases, args.top_k)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    hit1 = sum(r["rank"] == 1 for r in results) / len(results)
    hit3 = sum(r["rank"] is not None and r["rank"] <= 3 for r in results) / len(results)
    mrr = sum(1 / r["rank"] if r["rank"] else 0 for r in results) / len(results)

    print(f"\nDOCIQ retrieval eval: {len(cases)} questions over {n_chunks} chunks\n")
    for r in results:
        mark = "PASS" if r["rank"] == 1 else "near" if r["rank"] else "MISS"
        rank = f"rank {r['rank']}" if r["rank"] else f"not in top {args.top_k}"
        print(f"  [{mark}] {r['question'][:58]:<58} {rank}")

    print(f"\n  hit@1 {hit1:.0%}    hit@3 {hit3:.0%}    MRR {mrr:.3f}\n")

    if hit3 < args.min_hit3:
        print(f"FAIL: hit@3 {hit3:.0%} is below the {args.min_hit3:.0%} threshold\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
