"""Compare BM25, vector, and hybrid search using held-out document-ID labels."""

import argparse
import json
import random
import time
import hashlib
from datetime import datetime, timezone
from uuid import uuid4
from pathlib import Path

from retrieval import CANDIDATES, RRF_CONSTANT, DATA_DIR, INDEX_DIR
from supabase_store import hosted_search_settings, make_retriever


MODES = ("bm25", "vector", "hybrid")


def load_questions(split="dev"):
    if split not in {"dev", "test"}:
        raise ValueError("split must be dev or test")
    questions = [json.loads(line) for line in (DATA_DIR / "eval_questions.jsonl").read_text().splitlines()]
    random.Random(42).shuffle(questions)
    boundary = int(len(questions) * 0.8)
    return questions[:boundary] if split == "dev" else questions[boundary:]


def evaluate(retriever, questions, top_k=5, vector_weight=0.25, progress=None):
    summaries, details = [], []
    parent_search = retriever.manifest.get("backend") == "parent-search"
    questions = [question for question in questions if question["expected_doc_ids"]]
    completed, total = 0, len(questions) * len(MODES)
    for mode in MODES:
        rows = []
        for question in questions:
            expected = set(question["expected_doc_ids"])
            if not expected:
                continue  # No-answer questions require a separate abstention evaluation.
            started = time.perf_counter()
            results = retriever.search(question["question"], mode, top_k, vector_weight)
            latency_ms = (time.perf_counter() - started) * 1000
            retrieved = [result["doc_id"] for result in results]
            matched = expected & set(retrieved)
            first_hit = next((rank for rank, doc_id in enumerate(retrieved, 1) if doc_id in expected), None)
            rows.append({
                "question_id": question["question_id"], "mode": mode,
                "question": question["question"],
                "expected_doc_ids": sorted(expected), "retrieved_doc_ids": retrieved,
                "retrieved_chunk_ids": [result["chunk_id"] for result in results],
                "hit": float(bool(matched)), "recall": len(matched) / len(expected),
                "reciprocal_rank": 1 / first_hit if first_hit else 0,
                "latency_ms": latency_ms,
            })
            if parent_search:
                # A parent match is a query-dependent excerpt, so its ID alone
                # cannot reconstruct the text shown during the evaluation.
                rows[-1]["retrieved_passages"] = [
                    {key: result[key] for key in ("chunk_id", "doc_id", "title", "text", "char_start", "char_end")}
                    for result in results
                ]
            completed += 1
            if progress:
                progress(completed, total, f"{mode.upper()}: {completed}/{total} searches complete")
        if not rows:
            raise ValueError("No questions with ground-truth documents")
        summary = {
            "mode": mode, "questions": len(rows), "top_k_chunks": top_k,
            "hit_rate": sum(row["hit"] for row in rows) / len(rows),
            "document_recall": sum(row["recall"] for row in rows) / len(rows),
            "mrr": sum(row["reciprocal_rank"] for row in rows) / len(rows),
            "mean_latency_ms": sum(row["latency_ms"] for row in rows) / len(rows),
        }
        summaries.append(summary)
        details.extend(rows)
        print(json.dumps(summary, indent=2), flush=True)
    return summaries, details


def run_evaluation(retriever, split="dev", top_k=5, vector_weight=0.25, progress=None):
    if not retriever.manifest["full_corpus"]:
        raise ValueError("Evaluation requires a full-corpus index, not a --limit smoke test")
    questions = load_questions(split)
    try:
        summaries, details = evaluate(retriever, questions, top_k, vector_weight, progress)
    finally:
        retriever.tracer.flush()
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
    backend = retriever.manifest.get("backend")
    if backend == "supabase":
        settings = {"search_settings": {
            mode: hosted_search_settings(mode, top_k, vector_weight) for mode in MODES
        }}
    elif backend == "parent-search":
        settings = {"search_settings": {"hybrid": {"ranking_method": "reranked_parent_documents"}}}
    else:
        settings = {"candidates_per_search": CANDIDATES, "rrf_constant": RRF_CONSTANT}
    report = {
        "run_id": run_id, "created_at": now.isoformat(),
        "split": split, "split_seed": 42, "vector_weight": vector_weight,
        **settings,
        "questions_sha256": hashlib.sha256((DATA_DIR / "eval_questions.jsonl").read_bytes()).hexdigest(),
        "index": retriever.manifest, "summary": summaries, "questions": details,
    }
    folder = DATA_DIR / "evaluations"
    folder.mkdir(exist_ok=True)
    latest = DATA_DIR / f"retrieval_eval_{split}.json"
    if latest.exists():
        old = latest.read_bytes()
        archive = folder / f"previous_{split}_{hashlib.sha256(old).hexdigest()[:12]}.json"
        if not archive.exists():
            archive.write_bytes(old)
    payload = json.dumps(report, indent=2) + "\n"
    (folder / f"{split}_{run_id}.json").write_text(payload)
    pending = latest.with_suffix(".pending.json")
    pending.write_text(payload)
    pending.replace(latest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--vector-weight", type=float, default=0.25)
    parser.add_argument("--index-dir", type=Path)
    args = parser.parse_args()
    retriever = make_retriever(args.index_dir)
    run_evaluation(retriever, args.split, args.top_k, args.vector_weight)
    print(f"Saved: {DATA_DIR / f'retrieval_eval_{args.split}.json'}")


if __name__ == "__main__":
    main()
