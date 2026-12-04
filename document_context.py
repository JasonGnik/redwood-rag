"""Load the complete source records represented by ranked chunk hits."""

import pyarrow.dataset as ds

from retrieval import DATA_DIR


def whole_documents(hits, tracer):
    first_hits = {}
    for hit in hits:
        first_hits.setdefault(hit["source_row"], hit)
    if not first_hits:
        return []
    with tracer.span("load-whole-documents", {"matched_chunks": [h["chunk_id"] for h in hits]}) as span:
        if hits[0].get("backend") == "supabase":
            from supabase_store import fetch_parents
            records = fetch_parents(list(first_hits))
        else:
            records = ds.dataset(DATA_DIR / "docs.parquet", format="parquet").take(
                list(first_hits), columns=["doc_id", "title", "content"]
            ).to_pylist()
        sources = []
        for hit, doc in zip(first_hits.values(), records, strict=True):
            if doc["doc_id"] != hit["doc_id"]:
                raise ValueError("Source record and index disagree. Check the selected index.")
            text = doc["content"] or ""
            sources.append({
                **hit, "chunk_id": f"{hit['doc_id']}:{hit['source_row']}:full",
                "matched_chunk_id": hit["chunk_id"], "char_start": 0, "char_end": len(text),
                "matched_excerpt": text[hit["char_start"]:hit["char_end"]] if "char_start" in hit else "",
                "text": f"{doc['title']}\n\n{text}",
            })
        span["output"] = [{"source": s["chunk_id"], "matched_chunk": s["matched_chunk_id"],
                           "characters": s["char_end"]} for s in sources]
    return sources
