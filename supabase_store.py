"""Connection to FirstAgent's private tables on hosted Postgres."""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv


def connect(*, admin=False):
    load_dotenv(Path(__file__).with_name(".env"))
    role = "postgres" if admin else "firstagent_reader"
    secret = "FIRSTAGENT_SUPABASE_DB_PASSWORD" if admin else "FIRSTAGENT_SUPABASE_READER_PASSWORD"
    return psycopg.connect(host=os.environ["FIRSTAGENT_SUPABASE_HOST"], port=6543,
                           dbname="postgres", user=f"{role}.{os.environ['FIRSTAGENT_SUPABASE_REF']}",
                           password=os.environ[secret], sslmode="require", connect_timeout=15,
                           prepare_threshold=None, application_name="FirstAgent")


def cloud_index():
    load_dotenv(Path(__file__).with_name(".env"))
    if os.getenv("FIRSTAGENT_BACKEND") == "supabase":
        return "supabase://" + os.environ["FIRSTAGENT_SUPABASE_REF"]
    return None


def cloud_manifest():
    with connect() as db:
        row = db.execute("select manifest from search_index where name='firstagent' and ready").fetchone()
    if not row:
        raise ValueError("Supabase import is incomplete.")
    return {**row[0], "backend": "supabase", "project_ref": os.environ["FIRSTAGENT_SUPABASE_REF"],
            "keyword_method": "PostgreSQL indexed candidates + BM25", "vector_method": "pgvector halfvec cosine"}


def index_version(path):
    return str(path) if str(path).startswith("supabase://") else (Path(path) / "manifest.json").stat().st_mtime_ns


def make_retriever(path=None):
    from retrieval import INDEX_DIR, Retriever
    selected = path or cloud_index() or INDEX_DIR
    if str(selected).startswith("supabase://"):
        return SupabaseRetriever()
    return Retriever(Path(selected))


def fetch_chunks(db, ids):
    from psycopg.rows import dict_row
    with db.cursor(row_factory=dict_row) as cursor:
        cursor.execute("""select c.chunk_id, c.source_row, c.char_start, c.char_end, c.chunk_text as text,
                          d.doc_id, d.title, d.source_type from chunks c join documents d using(source_row)
                          where c.chunk_id = any(%s)""", (ids,))
        return {r["chunk_id"]: {**r, "backend": "supabase"} for r in cursor}


def fetch_parents(row_ids):
    from psycopg.rows import dict_row
    with connect() as db, db.cursor(row_factory=dict_row) as cur:
        cur.execute("select source_row,doc_id,title,content from documents where source_row=any(%s)", (row_ids,))
        records = {r["source_row"]: r for r in cur}
    return [records[i] for i in row_ids]


class SupabaseRetriever:
    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        from retrieval import DATA_DIR, load_tokenizer
        from tracing import Tracer
        self.manifest = cloud_manifest()
        self.embedding = DefaultEmbeddingFunction()
        self.tokenizer = load_tokenizer()
        self.tracer = Tracer(DATA_DIR / "traces.jsonl")
        self.last_trace = None

    def search(self, question, mode="hybrid", top_k=5, vector_weight=0.25):
        from pgvector import HalfVector
        from retrieval import CANDIDATES, fuse, tokenize
        if mode not in {"bm25", "vector", "hybrid"} or not question.strip() or top_k < 1 or not 0 <= vector_weight <= 1:
            raise ValueError("Supply a question, a supported mode, a positive result count and a weight between 0 and 1.")
        if len(self.tokenizer.encode(question).ids) > 256:
            raise ValueError("Question exceeds the embedding model's 256-token window")
        count = max(CANDIDATES, top_k)
        query_words = tokenize(question)
        words = list(dict.fromkeys(query_words))
        inputs = {"backend": "supabase", "project_ref": self.manifest["project_ref"], "question": question, "mode": mode,
                  "top_k": top_k, "vector_weight": vector_weight, "candidates_per_search": count}
        with self.tracer.span("retrieval", inputs) as trace, connect() as db:
            with self.tracer.span("postgres-keywords", {"enabled": mode != "vector"}) as stage:
                keyword = {}
                if mode != "vector" and words:
                    frequencies = db.execute("select term,chunk_count from search_terms where term=any(%s) "
                                             "order by chunk_count,term", (words,)).fetchall()
                    # The rarest matching terms identify candidates. Rank them with the full query.
                    seeds = []
                    matches = 0
                    for term, frequency in frequencies:
                        if seeds and (matches + frequency > 3000 or len(seeds) == 4):
                            break
                        seeds.append(term)
                        matches += frequency
                    if seeds:
                        keyword = dict(db.execute("""
                            with candidates as materialized (
                                select chunk_id, regexp_split_to_array(trim(both ' ' from regexp_replace(
                                    lower(chunk_text),'[^a-z0-9]+',' ','g')),' ') as tokens
                                from chunks where to_tsvector('simple', chunk_text) @@ to_tsquery('simple', %s)
                            ), weights as materialized (
                                select t.term, s.average_chunk_tokens, count(*) * case
                                  when t.chunk_count > s.imported_chunks / 2 then s.common_term_idf
                                  else ln((s.imported_chunks-t.chunk_count+0.5)/(t.chunk_count+0.5)) end as idf
                                from unnest(%s::text[]) as w(term)
                                join search_terms t on t.term=w.term cross join search_index s
                                where s.name='firstagent'
                                group by t.term,t.chunk_count,s.average_chunk_tokens,s.common_term_idf,s.imported_chunks
                            )
                            select c.chunk_id,sum(w.idf * tf.n * 2.5 / (tf.n + 1.5 *
                                (0.25 + 0.75 * cardinality(c.tokens) / w.average_chunk_tokens)))::float8 as score
                            from candidates c cross join weights w
                            cross join lateral (select cardinality(array_positions(c.tokens,w.term)) as n) tf
                            where tf.n>0 group by c.chunk_id order by score desc,c.chunk_id limit %s
                            """, (" | ".join(seeds), query_words, count)).fetchall())
                    stage["candidate_terms"] = seeds
                stage["output"] = keyword
            with self.tracer.span("pgvector-cosine", {"enabled": mode != "bm25"}) as stage:
                distances = {}
                if mode != "bm25":
                    vector = HalfVector(self.embedding([question])[0]).to_text()
                    pool_size = max(200, count)
                    db.execute("select set_config('hnsw.ef_search',%s,true)", (str(min(pool_size, 1000)),))
                    distances = dict(db.execute("""with candidates as materialized (
                        select chunk_id,embedding from chunks order by
                        (extensions.binary_quantize(embedding)::bit(384)) operator(extensions.<~>)
                        (extensions.binary_quantize(%s::extensions.halfvec)::bit(384)) limit %s)
                        select chunk_id, embedding operator(extensions.<=>) %s::extensions.halfvec as distance
                        from candidates order by distance,chunk_id limit %s""", (vector, pool_size, vector, count)).fetchall())
                stage["output"] = distances
            with self.tracer.span("weighted-rrf", {"vector_weight": vector_weight}) as stage:
                weight = {"bm25": 0, "vector": 1, "hybrid": vector_weight}[mode]
                ranked = fuse(keyword, distances, weight, top_k)
                chunks = fetch_chunks(db, [key for key, score in ranked])
                results = [{**chunks[key], "score": score, "bm25_score": None, "keyword_score": keyword.get(key),
                            "vector_distance": distances.get(key)} for key, score in ranked]
                stage["output"] = results
            trace["output"] = results
            self.last_trace = trace
        return results
