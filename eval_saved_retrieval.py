"""Replay development retrieval against saved chunk vectors and parent documents."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import semantic_reranking
from eval_retrieval import load_questions
from retrieval import CANDIDATES, CHUNK_TOKENS, OVERLAP_TOKENS, TOP_K, tokenize
from supabase_store import HYBRID_KEYWORD_CANDIDATES, keyword_plan, rank_hybrid


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def prepare_keywords(chunks, questions):
    query_words = {word for question in questions for word in tokenize(question["question"])}
    frequencies = Counter()
    postings = defaultdict(list)
    lengths = []
    for index, chunk in enumerate(chunks):
        tokens = Counter(tokenize(chunk["text"]))
        lengths.append(tokens.total())
        frequencies.update(tokens.keys())
        for word in tokens.keys() & query_words:
            postings[word].append((index, tokens[word]))
    frequencies_array = np.array(list(frequencies.values()))
    common_idf = 0.25 * np.log(
        (len(chunks) - frequencies_array + 0.5) / (frequencies_array + 0.5)
    ).mean()
    lengths = np.asarray(lengths)
    average_length = lengths.mean()
    penalty = 1.5 * (0.25 + 0.75 * lengths / average_length)
    contributions = {}
    for word, matches in postings.items():
        indices, counts = np.array(matches).T
        contributions[word] = (indices, counts * 2.5 / (counts + penalty[indices]))
    return frequencies, common_idf, average_length, contributions


def normalized_halfvecs(path):
    vectors = np.load(path).astype(np.float16).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def replay(vectors_dir, sample_dir, documents, *, full_development=False, query_embeddings=None, select=None):
    sample = json.loads((sample_dir / "sample20.json").read_text())
    hosted = json.loads((sample_dir / "hosted_compare.json").read_text())["rows"]
    sample_ids = [q["question_id"] for q in sample]
    if len(sample) != 20 or sample_ids != [r["question_id"] for r in hosted]:
        raise ValueError("The saved sample must match the 20-question hosted development comparison.")
    questions = load_questions("dev") if full_development else sample
    if [q["question_id"] for q in questions[:20]] != sample_ids:
        raise ValueError("The fixed sample does not match the start of the development split.")
    hosted_by_id = dict(zip(sample_ids, hosted, strict=True))
    chunks = read_jsonl(vectors_dir / "chunks.jsonl")
    metadata = read_jsonl(vectors_dir / "chunk_meta.jsonl")
    embeddings = normalized_halfvecs(vectors_dir / "chunk_embeddings.npy")
    queries = normalized_halfvecs(query_embeddings or sample_dir / "question_embeddings.npy")
    if len(chunks) != len(embeddings) or len(queries) != len(questions) or any(
        chunk["chunk_id"] != meta["chunk_id"] for chunk, meta in zip(chunks, metadata, strict=True)
    ):
        raise ValueError("Saved vectors and metadata disagree.")
    parents = pq.read_table(documents, columns=["doc_id", "title", "content"]).to_pylist()
    for source_row, parent in enumerate(parents):
        parent["source_row"] = source_row
    if any(parents[chunk["source_row"]]["doc_id"] != chunk["doc_id"] for chunk in chunks):
        raise ValueError("Saved chunk and parent IDs disagree.")

    frequencies, common_idf, average_length, contributions = prepare_keywords(chunks, questions)
    stride_fraction = (CHUNK_TOKENS - OVERLAP_TOKENS) / CHUNK_TOKENS
    average_parent_length = average_length * len(chunks) * stride_fraction / len(parents)
    chunk_ids = np.asarray([chunk["chunk_id"] for chunk in chunks])
    chunk_lookup = {chunk["chunk_id"]: chunk for chunk in chunks}
    similarities = embeddings @ queries.T
    rows = []
    keyword_limit = semantic_reranking.KEYWORD_CANDIDATES if select else HYBRID_KEYWORD_CANDIDATES
    vector_limit = semantic_reranking.VECTOR_CANDIDATES if select else CANDIDATES
    rank_limit = semantic_reranking.PARENT_CANDIDATES if select else TOP_K
    for index, question in enumerate(questions):
        words = tokenize(question["question"])
        known = {word: frequencies[word] for word in dict.fromkeys(words) if frequencies[word]}
        terms, weights = keyword_plan(words, known, len(chunks), common_idf)
        scores = np.zeros(len(chunks))
        eligible = np.zeros(len(chunks), dtype=bool)
        for word, weight in weights.items():
            matches, contribution = contributions[word]
            scores[matches] += weight * contribution
        # Offline approximation of the hosted full-text OR filter using exact tokens.
        for term in terms:
            eligible[contributions[term][0]] = True
        matches = np.flatnonzero(eligible & (scores > 0))
        keyword = matches[np.lexsort((chunk_ids[matches], -scores[matches]))][:keyword_limit]
        cosine = similarities[:, index]
        vector = np.lexsort((chunk_ids, -cosine))[:vector_limit]
        candidates = [(chunks[i]["chunk_id"], chunks[i]["source_row"], 1 - float(cosine[i]))
                      for i in np.union1d(keyword, vector)]
        source_rows = {key: source_row for key, source_row, _ in candidates}
        candidate_parents = [parents[i] for i in dict.fromkeys(source_rows.values())]
        ranked = rank_hybrid(candidates, candidate_parents, weights, average_parent_length, 0.25, rank_limit)
        rerank_outcome = None
        if select:
            choices = semantic_reranking.rerank_pool(ranked, candidate_parents, source_rows)
            try:
                positions = select(question["question"], choices) if len(choices) > 1 else []
                rerank_outcome = "ranked" if positions else "no_selection"
            except ValueError:
                positions = []
                rerank_outcome = "fallback"
            ranked = semantic_reranking.apply_ranking(ranked, positions, TOP_K)
        doc_ids = [chunk_lookup[key]["doc_id"] for key, _ in ranked]
        expected = list(dict.fromkeys(question["expected_doc_ids"]))
        ranks = [doc_ids.index(doc_id) + 1 if doc_id in doc_ids else None for doc_id in expected]
        before = hosted_by_id.get(question["question_id"], {})
        rows.append({
            "question_id": question["question_id"], "type": question["question_type"],
            "hosted_hybrid": before.get("hybrid"), "hosted_distinct_hybrid": before.get("hybrid_distinct5"),
            "offline_hybrid": "all" if all(ranks) else "any" if any(ranks) else "miss",
            "offline_expected_ranks": ranks, "offline_chunk_ids": [key for key, _ in ranked],
            **({"rerank_outcome": rerank_outcome} if select else {}),
        })
    fixed_sample = {
        key: sum(row[key] == "all" for row in rows[:len(sample)])
        for key in ("hosted_hybrid", "hosted_distinct_hybrid", "offline_hybrid")
    }
    report = {"rows": rows, "all_expected": fixed_sample}
    if full_development:
        report["fixed_sample_all_expected"] = fixed_sample
        report["all_expected"] = {"offline_hybrid": sum(row["offline_hybrid"] == "all" for row in rows)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors-dir", type=Path, required=True)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--full-development", action="store_true")
    parser.add_argument("--query-embeddings", type=Path, help="Saved vectors in the order of the selected questions")
    parser.add_argument("--semantic-rerank", action="store_true", help="Rerank the wider hybrid pool with Codex")
    args = parser.parse_args()
    if args.full_development and args.query_embeddings is None:
        parser.error("--full-development requires --query-embeddings for the seed-42 development split")
    print(json.dumps(replay(
        args.vectors_dir, args.sample_dir, args.documents,
        full_development=args.full_development, query_embeddings=args.query_embeddings,
        select=semantic_reranking.select_candidates if args.semantic_rerank else None,
    ), indent=2))
