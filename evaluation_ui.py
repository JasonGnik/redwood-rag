"""Browser controls and document-level failure review for retrieval evaluation."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from eval_retrieval import load_questions, run_evaluation
from retrieval import DATA_DIR, open_collection
from supabase_store import connect, fetch_chunks, index_version


@st.cache_resource(scope="session", show_spinner=False)
def review_collection(path):
    return open_collection(Path(path))


@st.cache_data(show_spinner=False)
def document_titles(source_version, hosted=False):
    if hosted:
        with connect() as db:
            titles = {}
            for doc_id, title, source_type in db.execute("select doc_id,title,source_type from documents"):
                titles.setdefault(doc_id, []).append(f"{title} ({source_type})")
            return titles
    docs = pd.read_parquet(DATA_DIR / "docs.parquet", columns=["doc_id", "title", "source_type"])
    titles = {}
    for row in docs.itertuples(index=False):
        titles.setdefault(row.doc_id, []).append(f"{row.title} ({row.source_type})")
    return titles


def render_evaluation(selected, manifest, get_retriever):
    st.subheader("Retrieval evaluation")
    st.write("Compare search results with the dataset’s labeled supporting documents.")
    questions = {question["question_id"]: question for question in load_questions("dev")}
    st.caption(f"{len(questions)} development questions · 26 final-test questions stay reserved · No answering LLM is evaluated here.")
    if not manifest["full_corpus"]:
        st.info("Select the full-corpus index to evaluate retrieval quality.")
        return

    backend = manifest.get("backend")
    hosted = backend == "supabase"
    parent_search = backend == "parent-search"
    unit = "documents" if parent_search else "chunks"
    default_top_k = 5
    if parent_search:
        from parent_retrieval import DEFAULT_TOP_K
        default_top_k = DEFAULT_TOP_K
    lexical = "Postgres keyword" if hosted else "BM25 keyword"
    with st.form("evaluation_form"):
        left, right = st.columns(2)
        with left:
            top_k = st.number_input(f"Evaluation: {unit} to return", 1, 20, default_top_k)
        with right:
            balance_label = "Evaluation: hybrid search balance" if parent_search else "Evaluation: vector contribution"
            vector_weight = st.slider(balance_label, 0, 100, 25, 5)
        st.caption(f"Each run tests {lexical}, vector search, and hybrid on the same development questions.")
        submitted = st.form_submit_button("Run development evaluation", type="primary")
    if submitted:
        progress = st.progress(0, text="Loading the full index…")

        def update(done, total, message):
            progress.progress(done / total, text=message)

        try:
            retriever = get_retriever(selected, index_version(selected))
            run_evaluation(retriever, top_k=int(top_k), vector_weight=vector_weight / 100, progress=update)
            st.success("Evaluation saved. Previous runs are preserved.")
        except Exception:
            st.error("Evaluation did not complete. Your previous saved results are unchanged.")
            return

    report_path = DATA_DIR / "retrieval_eval_dev.json"
    if not report_path.exists():
        st.info("Run the development evaluation to establish your baseline.")
        return
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        st.error("The saved report could not be read. Run a new evaluation.")
        return
    report_backend = report["index"].get("backend")
    if (report_backend != backend or report["index"].get("source_sha256") != manifest.get("source_sha256")
            or report["index"].get("chunk_count") != manifest.get("chunk_count")):
        st.info("The saved report belongs to a different index. Run an evaluation for the selected index.")
        return

    if report["index"] != manifest:
        st.caption(f"Historical retrieval scores from {report['index'].get('backend', 'local Chroma')}.")
    k = report["summary"][0]["top_k_chunks"]
    dense = round(report["vector_weight"] * 100)
    balance = f"hybrid balance {dense}%" if parent_search else f"hybrid {100 - dense}% keyword / {dense}% vector"
    st.write(f"**Saved results: top {k} {unit} · {balance}**")
    st.caption("Changing the controls does not change saved scores. Run the evaluation to test new settings.")
    labels = {"bm25": ("Postgres keyword" if report["index"].get("backend") == "supabase" else "BM25 keyword"), "vector": "Vector semantic", "hybrid": "Hybrid"}
    st.table([
        {
            "Method": labels[row["mode"]], "Questions": row["questions"],
            "Hit rate": f"{row['hit_rate']:.1%}",
            "Document recall": f"{row['document_recall']:.1%}",
            "MRR": f"{row['mrr']:.3f}",
            "Mean search time": f"{row['mean_latency_ms']:.0f} ms",
        }
        for row in report["summary"]
    ])
    st.caption("Hit rate: at least one labeled document found. Recall: fraction of expected documents found, averaged per question. MRR: how high the first labeled result ranks (1 is best). Timings include query embedding when used and can include cold-start effects.")
    st.info("A matching document ID counts as a hit even when the particular chunk lacks the answer. Inspect the passages below before judging answer readiness.")

    st.subheader("Review the failures")
    col1, col2 = st.columns(2)
    with col1:
        method = st.selectbox("Method to review", ["hybrid", "bm25", "vector"], format_func=labels.get)
    with col2:
        category = st.selectbox("Question results", ["Misses", "Partial matches", "All questions"])
    rows = [row for row in report["questions"] if row["mode"] == method]
    misses = sum(row["hit"] == 0 for row in rows)
    partials = sum(0 < row["recall"] < 1 for row in rows)
    st.write(f"**{misses} misses · {partials} partial matches · {len(rows) - misses - partials} found all labeled documents**")
    filtered = [row for row in rows if category == "All questions" or (category == "Misses" and not row["hit"]) or (category == "Partial matches" and 0 < row["recall"] < 1)]
    if not filtered:
        st.success("No questions in this category.")
        return
    by_id = {row["question_id"]: row for row in filtered}
    question_id = st.selectbox(
        "Question to inspect", list(by_id),
        format_func=lambda key: f"{key} · {questions[key]['question'][:100]}",
    )
    row, question = by_id[question_id], questions[question_id]
    st.write(f"**{question['question']}**")
    st.caption(f"Document recall for this question: {row['recall']:.0%}")
    with st.expander("Expected documents and reference answer", expanded=True):
        titles = document_titles(selected if hosted else (DATA_DIR / "docs.parquet").stat().st_mtime_ns, hosted)
        for doc_id in row["expected_doc_ids"]:
            for title in titles.get(doc_id, [doc_id]):
                st.write(title)
            st.caption(doc_id)
            if len(titles.get(doc_id, [])) > 1:
                st.warning("The dataset reuses this document ID for different records, so this question’s document label is ambiguous.")
        st.write("**Reference answer**")
        st.markdown(question["gold_answer"])
        st.caption("The reference answer is shown for review only. It is never sent to the retrieval tool.")
    with st.expander("Show the retrieved passages" if parent_search else "Show the retrieved chunks"):
        # Read only the selected records; no need to load BM25 merely to review a report.
        if report_backend == "parent-search":
            chunks = {c["chunk_id"]: (c["text"], c) for c in row.get("retrieved_passages", [])}
        elif report_backend == "supabase":
            with connect() as db:
                chunks = {key: (c["text"], c) for key, c in fetch_chunks(db, row["retrieved_chunk_ids"]).items()}
        else:
            matches = review_collection(selected).get(ids=row["retrieved_chunk_ids"], include=["documents", "metadatas"])
            chunks = {
                chunk_id: (text, metadata)
                for chunk_id, text, metadata in zip(matches["ids"], matches["documents"], matches["metadatas"])
            }
        expected = set(row["expected_doc_ids"])
        for rank, chunk_id in enumerate(row["retrieved_chunk_ids"], 1):
            if chunk_id not in chunks:
                st.warning(f"Saved chunk {chunk_id} is no longer available.")
                continue
            text, metadata = chunks[chunk_id]
            with st.container(border=True):
                status = "Labeled document" if metadata["doc_id"] in expected else "Other document"
                st.write(f"**{rank}. {metadata['title']}**")
                st.caption(f"{status} · {chunk_id}")
                length = metadata["char_end"] - metadata["char_start"]
                st.markdown(text[-length:] if length else "")
    st.download_button("Download evaluation report", json.dumps(report, indent=2), "retrieval-evaluation.json", "application/json")
