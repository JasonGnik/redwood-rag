"""Build the local vector database once; no hosted account or API key needed."""

import argparse
import json
from itertools import zip_longest

import pandas as pd
from retrieval import (
    CHUNK_TOKENS, DATA_DIR, INDEX_DIR, MODEL, OVERLAP_TOKENS,
    chunk_documents, fingerprint, load_tokenizer, open_collection,
)


def build(index_dir=INDEX_DIR, limit=None, progress=None, resume=False):
    if index_dir.exists() and not resume:
        raise FileExistsError(f"{index_dir} already exists. Choose a new --index-dir.")
    if resume and (index_dir / "manifest.json").exists():
        raise FileExistsError("This index is already complete.")
    docs = pd.read_parquet(DATA_DIR / "docs.parquet")
    total_docs = len(docs)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        docs = docs.head(limit)
    print(f"Chunking {len(docs)} documents...", flush=True)
    if progress:
        progress(0, 0, f"Preparing chunks from {len(docs):,} documents…")
    tokenizer = load_tokenizer()
    chunks = list(chunk_documents(docs, tokenizer))
    if not chunks:
        raise ValueError("No document content to index")
    if resume:
        # Compare every chunk before reusing embeddings: source text, IDs, offsets,
        # titles, and chunk settings must match the interrupted build exactly.
        with (index_dir / "chunks.jsonl").open() as handle:
            stored = (json.loads(line) for line in handle)
            if any(current != previous for current, previous in zip_longest(chunks, stored)):
                raise ValueError("Source data or chunk settings changed; use a new index directory.")
        collection = open_collection(index_dir)
        existing_ids = set(collection.get(include=[])["ids"])
        if not existing_ids.issubset({chunk["chunk_id"] for chunk in chunks}):
            raise ValueError("The existing database contains unexpected chunk IDs.")
    else:
        index_dir.mkdir(parents=True)
        collection = open_collection(index_dir, create=True)
        existing_ids = set()
        with (index_dir / "chunks.jsonl").open("w") as handle:
            for chunk in chunks:
                handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    done = len(existing_ids)
    print(f"Embedding {len(chunks)} chunks from {len(docs)} documents...", flush=True)
    if resume:
        print(f"Resuming with {done:,} chunks already stored.", flush=True)
    if progress:
        progress(done, len(chunks), f"Embedding {len(chunks):,} chunks…")
    for start in range(0, len(chunks), 128):
        batch = [chunk for chunk in chunks[start:start + 128] if chunk["chunk_id"] not in existing_ids]
        if not batch:
            continue
        collection.add(
            ids=[chunk["chunk_id"] for chunk in batch],
            documents=[chunk["text"] for chunk in batch],
            metadatas=[{key: value for key, value in chunk.items() if key != "text"} for chunk in batch],
        )
        done += len(batch)
        print(f"Indexed {done}/{len(chunks)}", flush=True)
        if progress:
            progress(done, len(chunks), f"Embedded {done:,} of {len(chunks):,} chunks")
    if collection.count() != len(chunks):
        raise ValueError("Stored vector count does not match the chunk count.")
    manifest = {
        "embedding_model": MODEL, "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS, "document_count": len(docs),
        "full_corpus": len(docs) == total_docs, "chunk_count": len(chunks),
        "unique_document_ids": int(docs["doc_id"].nunique()),
        "source_sha256": fingerprint(DATA_DIR / "docs.parquet"),
    }
    pending_manifest = index_dir / "manifest.pending.json"
    pending_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    pending_manifest.replace(index_dir / "manifest.json")
    print(f"Ready: {index_dir}")


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--limit", type=int, help="Small smoke test only; omit for the real index")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted build with matching source chunks")
    args = parser.parse_args()
    build(args.index_dir, args.limit, resume=args.resume)
