"""Connection to FirstAgent's private tables on hosted Postgres."""

import os
from collections import Counter
from math import log
from pathlib import Path

import psycopg
from dotenv import load_dotenv

import semantic_reranking


HYBRID_KEYWORD_CANDIDATES = 300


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
        row = db.execute("""select manifest, imported_chunks, average_chunk_tokens, common_term_idf
                            from search_index where name='firstagent' and ready""").fetchone()
    if not row:
        raise ValueError("Supabase import is incomplete.")
    hybrid_method = "Parent BM25 + chunk cosine"
    if os.getenv("FIRSTAGENT_SEMANTIC_RERANK") == "1":
        hybrid_method += " + Codex reranking"
    return {**row[0], "backend": "supabase", "project_ref": os.environ["FIRSTAGENT_SUPABASE_REF"],
            "keyword_method": "PostgreSQL full-text candidates + BM25",
            "vector_method": "Exact pgvector halfvec cosine", "hybrid_method": hybrid_method,
            "imported_chunks": row[1], "average_chunk_tokens": row[2], "common_term_idf": row[3]}


def index_version(path):
    return str(path) if str(path).startswith("supabase://") else (Path(path) / "manifest.json").stat().st_mtime_ns


def make_retriever(path=None):
    import json

    from retrieval import DATA_DIR, INDEX_DIR, Retriever
    selected = path or cloud_index()
    if selected is None:
        parent_index = DATA_DIR / "parent-index"
        selected = parent_index if (parent_index / "manifest.json").is_file() else INDEX_DIR
    if str(selected).startswith("supabase://"):
        return SupabaseRetriever()
    selected = Path(selected)
    manifest = selected / "manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text()).get("backend") == "parent-search":
        from parent_retrieval import ParentRetriever
        return ParentRetriever(selected)
    return Retriever(selected)


def fetch_chunks(db, ids):
    from psycopg.rows import dict_row
    with db.cursor(row_factory=dict_row) as cursor:
        cursor.execute("""select c.chunk_id, c.source_row, c.char_start, c.char_end, c.chunk_text as text,
                          d.doc_id, d.title, d.source_type from chunks c join documents d using(source_row)
                          where c.chunk_id = any(%s)""", (ids,))
        return {r["chunk_id"]: {**r, "backend": "supabase"} for r in cursor}


def _read_parents(db, row_ids):
    from psycopg.rows import dict_row
    with db.cursor(row_factory=dict_row) as cur:
        cur.execute("select source_row,doc_id,title,content from documents where source_row=any(%s)", (row_ids,))
        records = {r["source_row"]: r for r in cur}
    return [records[i] for i in row_ids]


def fetch_parents(row_ids):
    with connect() as db:
        return _read_parents(db, row_ids)


def keyword_plan(query_words, frequencies, chunk_count, common_idf):
    """Use all moderately selective terms for the OR filter, scoring with the full query."""
    repeats = Counter(query_words)
    weights = {}
    for term, frequency in frequencies.items():
        idf = (common_idf if frequency > chunk_count / 2
               else log((chunk_count - frequency + 0.5) / (frequency + 0.5)))
        weights[term] = repeats[term] * idf
    terms = [term for term, frequency in frequencies.items() if frequency <= chunk_count / 10]
    if not terms and frequencies:
        terms = [min(frequencies, key=lambda term: (frequencies[term], term))]
    return terms, weights


def search_keywords(db, terms, weights, average_length, count):
    if not terms:
        return {}
    return dict(db.execute("""
        with candidates as materialized (
            select chunk_id, regexp_split_to_array(trim(both ' ' from regexp_replace(
                lower(chunk_text),'[^a-z0-9]+',' ','g')),' ') as tokens
            from chunks where to_tsvector('simple', chunk_text) @@ to_tsquery('simple', %s)
        )
        select c.chunk_id, sum(w.idf * tf.n * 2.5 / (tf.n + 1.5 *
            (0.25 + 0.75 * cardinality(c.tokens) / %s)))::float8 as score
        from candidates c
        cross join unnest(%s::text[], %s::float8[]) as w(term, idf)
        cross join lateral (select cardinality(array_positions(c.tokens,w.term)) as n) tf
        where tf.n > 0
        group by c.chunk_id having sum(w.idf * tf.n) > 0
        order by score desc,c.chunk_id limit %s
        """, (" | ".join(terms), average_length, list(weights), list(weights.values()), count)).fetchall())


def search_cosine(db, vector, count, keyword_ids):
    """Search stored halfvecs directly and score lexical candidates in the same space."""
    return db.execute("""
        with query_vector as (select %s::extensions.halfvec as embedding),
        nearest as materialized (
            select c.chunk_id, c.source_row, c.embedding operator(extensions.<=>) q.embedding as distance
            from chunks c cross join query_vector q order by distance,c.chunk_id limit %s
        )
        select chunk_id,source_row,distance from nearest
        union all
        select c.chunk_id,c.source_row,c.embedding operator(extensions.<=>) q.embedding
        from chunks c cross join query_vector q
        where c.chunk_id = any(%s) and c.chunk_id not in (select chunk_id from nearest)
        order by distance,chunk_id
        """, (vector, count, keyword_ids)).fetchall()


def rank_hybrid(candidates, parents, weights, average_length, vector_weight, top_k):
    """Score against each full parent, returning its strongest matching chunk."""
    from retrieval import tokenize

    lexical = {}
    for parent in parents:
        tokens = tokenize(f"{parent['title']}\n{parent['content']}")
        frequencies = Counter(tokens)
        length_penalty = 1.5 * (0.25 + 0.75 * len(tokens) / average_length)
        lexical[parent["source_row"]] = sum(
            idf * 2.5 * frequencies[term] / (frequencies[term] + length_penalty)
            for term, idf in weights.items() if term in frequencies
        )
    lexical_max = max(lexical.values(), default=0) or 1
    similarities = {key: max(0.0, 1 - distance) for key, _, distance in candidates}
    cosine_max = max(similarities.values(), default=0) or 1
    scored = [
        (key, parent, (1 - vector_weight) * lexical[parent] / lexical_max
         + vector_weight * similarities[key] / cosine_max)
        for key, parent, _ in candidates
    ]
    ranked = []
    seen = set()
    for key, parent, score in sorted(scored, key=lambda row: (-row[2], -similarities[row[0]], row[0])):
        if parent not in seen:
            ranked.append((key, score))
            seen.add(parent)
            if len(ranked) == top_k:
                break
    return ranked


def hosted_search_settings(mode, top_k, vector_weight):
    """Return ranking settings and limits for keyword hits and nearest vector hits."""
    from retrieval import CANDIDATES, RRF_CONSTANT

    weight = {"bm25": 0, "vector": 1, "hybrid": vector_weight}[mode]
    hybrid = 0 < weight < 1
    keyword_limit = HYBRID_KEYWORD_CANDIDATES if hybrid else CANDIDATES
    settings = {
        "vector_weight": weight,
        "keyword_candidates": max(keyword_limit, top_k) if weight < 1 else 0,
        "vector_candidates": max(CANDIDATES, top_k) if weight > 0 else 0,
    }
    if hybrid:
        settings["ranking_method"] = "normalized_parent_bm25_plus_chunk_cosine"
        if os.getenv("FIRSTAGENT_SEMANTIC_RERANK") == "1":
            settings.update(
                keyword_candidates=max(semantic_reranking.KEYWORD_CANDIDATES, top_k),
                vector_candidates=max(semantic_reranking.VECTOR_CANDIDATES, top_k),
                ranking_method="codex_rerank_parent_hybrid",
                rerank_candidates=semantic_reranking.PARENT_CANDIDATES,
                rerank_model=semantic_reranking.MODEL,
                rerank_reasoning_effort=semantic_reranking.REASONING_EFFORT,
            )
    else:
        settings.update(ranking_method="weighted_rrf", rrf_constant=RRF_CONSTANT)
    return settings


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
        from retrieval import CHUNK_TOKENS, OVERLAP_TOKENS, fuse, tokenize
        if mode not in {"bm25", "vector", "hybrid"} or not question.strip() or top_k < 1 or not 0 <= vector_weight <= 1:
            raise ValueError("Supply a question, a supported mode, a positive result count and a weight between 0 and 1.")
        if len(self.tokenizer.encode(question).ids) > 256:
            raise ValueError("Question exceeds the embedding model's 256-token window")
        settings = hosted_search_settings(mode, top_k, vector_weight)
        weight = settings["vector_weight"]
        keyword_count = settings["keyword_candidates"]
        vector_count = settings["vector_candidates"]
        hybrid = bool(keyword_count and vector_count)
        rerank_count = settings.get("rerank_candidates", 0)
        query_words = tokenize(question)
        self.last_trace = None
        inputs = {"backend": "supabase", "project_ref": self.manifest["project_ref"], "question": question, "mode": mode,
                  "top_k": top_k, **settings}
        with self.tracer.span("retrieval", inputs) as trace:
            keyword, weights = {}, {}
            choices = []
            with connect() as db:
                with self.tracer.span("postgres-keywords", {"enabled": bool(keyword_count)}) as stage:
                    if keyword_count and query_words:
                        frequencies = dict(db.execute("select term,chunk_count from search_terms where term=any(%s)",
                                                      (list(dict.fromkeys(query_words)),)).fetchall())
                        terms, weights = keyword_plan(query_words, frequencies, self.manifest["imported_chunks"],
                                                      self.manifest["common_term_idf"])
                        keyword = search_keywords(db, terms, weights, self.manifest["average_chunk_tokens"], keyword_count)
                        stage["candidate_terms"] = terms
                    stage["output"] = keyword
                candidates = []
                with self.tracer.span("pgvector-cosine", {"enabled": bool(vector_count)}) as stage:
                    if vector_count:
                        vector = HalfVector(self.embedding([question])[0]).to_text()
                        candidates = search_cosine(db, vector, vector_count, list(keyword))
                    distances = {key: distance for key, _, distance in candidates}
                    stage["output"] = distances
                with self.tracer.span("rank-chunks", {"distinct_parents": hybrid}) as stage:
                    if hybrid:
                        source_rows = {key: parent for key, parent, _ in candidates}
                        parents = _read_parents(db, list(dict.fromkeys(source_rows.values())))
                        # Estimate the full-document average from the imported chunk stats and stride.
                        stride_fraction = (CHUNK_TOKENS - OVERLAP_TOKENS) / CHUNK_TOKENS
                        average_length = (self.manifest["average_chunk_tokens"] * self.manifest["imported_chunks"]
                                          * stride_fraction / self.manifest["document_count"])
                        ranked = rank_hybrid(candidates, parents, weights, average_length, weight, max(top_k, rerank_count))
                        if rerank_count:
                            choices = semantic_reranking.rerank_pool(ranked, parents, source_rows)
                    else:
                        ranked = fuse(keyword, distances, weight, top_k)
                    stage["output"] = ranked
                chunks = fetch_chunks(db, [key for key, _ in ranked])
            positions = []
            if len(choices) > 1:
                with self.tracer.span("rerank-parents", {"candidates": len(choices)}) as stage:
                    try:
                        positions = semantic_reranking.select_candidates(question, choices)
                    except ValueError:
                        stage["fallback"] = True
                    stage["output"] = positions
            ranked = semantic_reranking.apply_ranking(ranked, positions, top_k)
            results = [{**chunks[key], "score": score, "bm25_score": None, "keyword_score": keyword.get(key),
                        "vector_distance": distances.get(key)} for key, score in ranked]
            trace["output"] = results
            self.last_trace = trace
        return results
