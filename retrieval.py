"""Plain Python hybrid retrieval: BM25 + Chroma HNSW + weighted rank fusion."""

import hashlib
import json
import re
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from tracing import Tracer


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INDEX_DIR = DATA_DIR / "index"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION = "enterprise_chunks"
CHUNK_TOKENS = 200
OVERLAP_TOKENS = 40
TITLE_TOKENS = 40
TOP_K = 5
CANDIDATES = 50
RRF_CONSTANT = 60


def load_tokenizer():
    tokenizer = Tokenizer.from_pretrained(MODEL)
    # The downloaded tokenizer config enables 128-token truncation/padding.
    # Chunking must see the entire document, including text near its end.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def fingerprint(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def open_collection(index_dir, create=False):
    client = chromadb.PersistentClient(
        path=str(Path(index_dir) / "chroma"),
        settings=Settings(anonymized_telemetry=False),
    )
    embedding = DefaultEmbeddingFunction()
    if create:
        return client.create_collection(
            COLLECTION,
            embedding_function=embedding,
            configuration={"hnsw": {"space": "cosine", "ef_search": 100}},
        )
    return client.get_collection(COLLECTION, embedding_function=embedding)


def chunk_documents(docs, tokenizer):
    """Use token offsets to preserve the original text and record provenance."""
    for source_row, doc in enumerate(docs.itertuples(index=False)):
        content = doc.content or ""
        encoded = tokenizer.encode(content, add_special_tokens=False)
        title = doc.title or ""
        title_encoding = tokenizer.encode(title, add_special_tokens=False)
        if len(title_encoding.ids) > TITLE_TOKENS:
            title = title[:title_encoding.offsets[TITLE_TOKENS - 1][1]]
        for number, start in enumerate(
            range(0, len(encoded.ids), CHUNK_TOKENS - OVERLAP_TOKENS)
        ):
            end = min(start + CHUNK_TOKENS, len(encoded.ids))
            char_start = encoded.offsets[start][0]
            char_end = encoded.offsets[end - 1][1]
            text = f"{title}\n\n{content[char_start:char_end]}"
            # MiniLM's default embedding window is 256 tokens, including specials.
            if len(tokenizer.encode(text).ids) > 256:
                raise ValueError(f"Chunk exceeds embedding window: {doc.doc_id}:{number}")
            yield {
                # The source corpus reuses two document IDs for different content.
                "chunk_id": f"{doc.doc_id}:{source_row}:{number}",
                "doc_id": doc.doc_id,
                "source_row": source_row,
                "title": doc.title,
                "source_type": doc.source_type,
                "char_start": char_start,
                "char_end": char_end,
                "text": text,
            }
            if end == len(encoded.ids):
                break


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def fuse(keyword_ids, vector_ids, vector_weight=0.25, top_k=TOP_K):
    """Weights apply to reciprocal ranks, never to incompatible raw scores."""
    scores = {}
    for ids, weight in [(keyword_ids, 1 - vector_weight), (vector_ids, vector_weight)]:
        if weight == 0:
            continue
        for rank, chunk_id in enumerate(ids, 1):
            scores[chunk_id] = scores.get(chunk_id, 0) + weight / (RRF_CONSTANT + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]


class Retriever:
    def __init__(self, index_dir=INDEX_DIR, trace_path=None):
        self.index_dir = Path(index_dir)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError("No completed index. Run: python build_index.py")
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest["source_sha256"] != fingerprint(DATA_DIR / "docs.parquet"):
            raise ValueError("Documents changed. Build a new index before searching.")
        self.chunks = [
            json.loads(line)
            for line in (self.index_dir / "chunks.jsonl").read_text().splitlines()
        ]
        self.by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        self.bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in self.chunks])
        self.collection = open_collection(self.index_dir)
        if self.collection.count() != len(self.chunks):
            raise ValueError("Incomplete vector index; build a new index.")
        self.tokenizer = load_tokenizer()
        self.tracer = Tracer(trace_path or DATA_DIR / "traces.jsonl")
        self.last_trace = None

    def search(self, question, mode="hybrid", top_k=TOP_K, vector_weight=0.25):
        if mode not in {"bm25", "vector", "hybrid"}:
            raise ValueError("mode must be bm25, vector, or hybrid")
        if not question.strip() or top_k < 1 or not 0 <= vector_weight <= 1:
            raise ValueError("Supply a question, positive top_k, and weight between 0 and 1")
        if len(self.tokenizer.encode(question).ids) > 256:
            raise ValueError("Question exceeds the embedding model's 256-token window")
        count = min(max(CANDIDATES, top_k), len(self.chunks))
        self.last_trace = None
        with self.tracer.span("retrieval", {
            "question": question, "mode": mode, "top_k": top_k,
            "vector_weight": vector_weight, "candidates_per_search": count,
        }) as trace:
            keyword_ids, vector_ids = [], []
            with self.tracer.span("bm25", {"enabled": mode != "vector"}) as stage:
                keyword_scores = {}
                if mode != "vector":
                    scores = self.bm25.get_scores(tokenize(question))
                    for i in np.argsort(-scores, kind="stable")[:count]:
                        if scores[i] > 0:
                            keyword_scores[self.chunks[i]["chunk_id"]] = float(scores[i])
                    keyword_ids = list(keyword_scores)
                stage["output"] = keyword_scores
            with self.tracer.span("embedding-and-hnsw", {"enabled": mode != "bm25"}) as stage:
                vector_distances = {}
                if mode != "bm25":
                    matches = self.collection.query(
                        query_texts=[question], n_results=count, include=["distances"]
                    )
                    vector_ids = matches["ids"][0]
                    vector_distances = dict(zip(vector_ids, matches["distances"][0]))
                stage["output"] = vector_distances
            weight = {"bm25": 0.0, "vector": 1.0, "hybrid": vector_weight}[mode]
            with self.tracer.span("weighted-rrf", {"vector_weight": weight}) as stage:
                results = []
                for chunk_id, score in fuse(keyword_ids, vector_ids, weight, top_k):
                    results.append({
                        **self.by_id[chunk_id], "score": score,
                        "bm25_score": keyword_scores.get(chunk_id),
                        "vector_distance": vector_distances.get(chunk_id),
                    })
                stage["output"] = results
            trace["output"] = results
            self.last_trace = trace
            return results
