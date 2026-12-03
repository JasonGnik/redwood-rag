"""Copy the completed local index into the dedicated Supabase project, with resumable batches."""

import json
import os
from collections import Counter
from itertools import islice
from pathlib import Path

import pandas as pd
from pgvector import HalfVector
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.types.json import Jsonb

from retrieval import DATA_DIR, INDEX_DIR, fingerprint, open_collection, tokenize
from supabase_store import connect


def prepare_terms(db):
    if db.execute("select average_chunk_tokens from search_index where name='firstagent'").fetchone()[0]:
        return
    counts = Counter()
    tokens_total = 0
    chunks_total = 0
    with (INDEX_DIR / "chunks.jsonl").open() as file:
        for line in file:
            words = tokenize(json.loads(line)["text"])
            counts.update(set(words))
            tokens_total += len(words)
            chunks_total += 1
    if not db.execute("select exists(select from search_terms)").fetchone()[0]:
        with db.cursor().copy("copy search_terms(term,chunk_count) from stdin") as cp:
            for term, count in counts.items():
                cp.write_row((term, count))
    from math import log
    mean_idf = sum(log((chunks_total - n + .5) / (n + .5)) for n in counts.values()) / len(counts)
    db.execute("update search_index set average_chunk_tokens=%s,common_term_idf=%s where name='firstagent'",
               (tokens_total / chunks_total, .25 * mean_idf))


def migrate():
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text())
    if not manifest["full_corpus"] or fingerprint(DATA_DIR / "docs.parquet") != manifest["source_sha256"]:
        raise ValueError("A completed index matching the source corpus is required.")
    docs = pd.read_parquet(DATA_DIR / "docs.parquet", columns=["doc_id", "source_type", "title", "content"])
    vectors = open_collection(INDEX_DIR)
    with connect(admin=True) as db:
        db.execute(Path(__file__).with_name("supabase").joinpath("schema.sql").read_text())
        for table in ["documents", "chunks", "search_index", "search_terms"]:
            name = sql.Identifier(table)
            db.execute(sql.SQL("drop policy if exists firstagent_read on {}").format(name))
            db.execute(sql.SQL("create policy firstagent_read on {} for select to firstagent_reader using (true)").format(name))
        db.execute(sql.SQL("alter role firstagent_reader password {}").format(sql.Literal(os.environ["FIRSTAGENT_SUPABASE_READER_PASSWORD"])))
        db.execute("insert into search_index(name,manifest) values('firstagent',%s) on conflict do nothing", (Jsonb(manifest),))
        stored, offset = db.execute("select manifest,imported_chunks from search_index where name='firstagent' for update").fetchone()
        if stored != manifest:
            raise ValueError("The destination contains a different index.")
        if not db.execute("select exists(select from documents)").fetchone()[0]:
            with db.cursor().copy("copy documents(source_row,doc_id,source_type,title,content) from stdin") as cp:
                for item in enumerate(docs.itertuples(index=False, name=None)):
                    idx, fields = item
                    cp.write_row((idx, *(s.replace("\x00", "␀") for s in fields)))
        if db.execute("select count(*) from documents").fetchone()[0] != manifest["document_count"]:
            raise ValueError("Source document count mismatch.")
        db.commit()
        register_vector(db)
        print(f"Documents ready, continuing at chunk {offset}.", flush=True)
        with (INDEX_DIR / "chunks.jsonl").open() as source:
            for _ in islice(source, offset):
                pass
            while lines := list(islice(source, 2000)):
                batch = [json.loads(line) for line in lines]
                stored = vectors.get(ids=[c["chunk_id"] for c in batch], include=["embeddings"])
                by_id = dict(zip(stored["ids"], stored["embeddings"], strict=True))
                with db.cursor().copy("copy chunks(chunk_id,source_row,char_start,char_end,chunk_text,embedding) from stdin (format binary)") as cp:
                    cp.set_types(["text", "int4", "int4", "int4", "text", "halfvec"])
                    for c in batch:
                        cp.write_row((c["chunk_id"], c["source_row"], c["char_start"], c["char_end"],
                                      c["text"].replace("\x00", "␀"), HalfVector(by_id[c["chunk_id"]])))
                offset += len(batch)
                db.execute("update search_index set imported_chunks=%s where name='firstagent'", (offset,))
                db.commit()
                print(f"{offset}/{manifest['chunk_count']}", flush=True)
        count = db.execute("select count(*) from chunks").fetchone()[0]
        if count != manifest["chunk_count"]:
            raise ValueError("Imported chunk count does not match the index.")
        db.execute("create index if not exists firstagent_keywords on chunks using gin(to_tsvector('simple',chunk_text))")
        prepare_terms(db)
        db.execute(Path(__file__).with_name("supabase").joinpath("search_indexes.sql").read_text())
        db.execute("analyze chunks")
        db.execute("analyze documents")
        db.execute("update search_index set ready=true where name='firstagent'")
        db.commit()
        print("Cloud index ready.", flush=True)


if __name__ == "__main__":
    migrate()
