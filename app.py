"""A local browser playground around the plain Python retrieval tool."""

import json
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import streamlit as st

from source_ui import render_cited_answer, render_results
from answering import (ANSWER_MODEL, PARENT_ANSWER_MODEL, INSTRUCTIONS, REVIEW_INSTRUCTIONS,
                       FINAL_INSTRUCTIONS, answer_question, review_answer)
from answer_evaluation_ui import render_answer_evaluation
from build_index import build
from eval_retrieval import load_questions
from document_context import whole_documents
from evaluation_ui import render_evaluation
from retrieval import DATA_DIR, INDEX_DIR
from supabase_store import cloud_index, cloud_manifest, index_version, make_retriever


st.set_page_config(page_title="FirstAgent · Retrieval playground", page_icon="🔎", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
    .block-container { max-width: 1160px; padding-top: 4rem; }
    .cited-answer {line-height:1.85}
    .cited-answer sup a {padding:0 .12em;text-decoration:none}
    .source-list {max-height:60vh;overflow:auto;overscroll-behavior:contain}
    .source-card {padding:.8rem;border-bottom:1px solid #d6dee8}
    .source-card summary {cursor:pointer;font-weight:600}
    .source-card small {color:#475569;overflow-wrap:anywhere}
    .source-body {white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;margin:.6rem 0}
    .source-body mark {background:#ffec9c;color:#242018}
    .quote-target {scroll-margin-top:1rem}
    .quote-target:target + mark {background:#ffda64;outline:1px solid #ad7800}
    .source-card:has(.quote-target:target) {border-left:3px solid #ad7800}
    h1 { letter-spacing: -0.04em; }
    [data-testid="stMetricValue"] { font-size: 1.7rem; }
    [data-testid="stSidebar"] { border-right: 1px solid #e2e8f0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(scope="session", show_spinner="Loading the search index…")
def get_retriever(path, manifest_version):
    return make_retriever(path)


@st.cache_data(ttl=60, show_spinner=False)
def hosted_manifest(ref):
    return cloud_manifest()


def available_indexes():
    if ref := cloud_index():
        return [(ref, hosted_manifest(ref))]
    indexes = []
    for manifest_path in sorted(DATA_DIR.glob("*/manifest.json")):
        try:
            manifest = json.loads(manifest_path.read_text())
            indexes.append((manifest_path.parent, manifest))
        except (OSError, ValueError):
            continue
    return sorted(indexes, key=lambda item: (
        not item[1]["full_corpus"], item[1].get("backend") != "parent-search",
    ))


def run_build():
    # Keep incomplete attempts separate, so retries never overwrite an existing DB.
    target = INDEX_DIR
    if target.exists():
        target = DATA_DIR / f"index_{datetime.now():%Y%m%d_%H%M%S_%f}"
    progress = st.progress(0, text="Preparing the full index…")

    def update(done, total, message):
        progress.progress(done / total if total else 0, text=message)

    try:
        with st.spinner("Building the full index. Keep this page open; this can take a while."):
            build(target, progress=update)
        st.session_state["pending_index_path"] = str(target)
        st.session_state.pop("last_run", None)
        st.rerun()
    except Exception:
        st.error("The build could not finish. Your source data is safe. You can retry with a new index.")


if "pending_index_path" in st.session_state:
    st.session_state["index_path"] = st.session_state.pop("pending_index_path")
try:
    indexes = available_indexes()
except Exception:
    st.error("The configured search index is unavailable. Check the Supabase connection and import status.")
    st.stop()
with st.sidebar:
    view = st.radio("Workspace", ["Search", "Evaluation"],
                    index=int(st.query_params.get("view") == "evaluation"), key="workspace_view")
    st.divider()
    st.subheader("Your knowledge source")
    st.caption("Jira tickets and Confluence pages from Redwood Inference, a fictional company.")
    if indexes:
        paths = [str(path) for path, _ in indexes]
        manifests = {str(path): manifest for path, manifest in indexes}
        if st.session_state.get("index_path") not in paths:
            st.session_state["index_path"] = paths[0]
        selected = st.selectbox(
            "Search index", paths, key="index_path",
            format_func=lambda path: (
                f"{'Full corpus' if manifests[path]['full_corpus'] else 'Small test'} · "
                f"{manifests[path]['document_count']:,} documents"
            ),
        )
        manifest = manifests[selected]
        if manifest.get("backend") != "parent-search":
            st.caption(f"{manifest['chunk_count']:,} searchable chunks · MiniLM embeddings")
        if manifest.get("backend") == "supabase":
            st.link_button("Open Supabase tables", f"https://supabase.com/dashboard/project/{manifest['project_ref']}/editor")
    else:
        selected = None
        st.info("Build an index to start searching.")
    if not any(manifest["full_corpus"] for _, manifest in indexes):
        st.divider()
        st.write("**Ready for the full dataset?**")
        st.caption("Build embeddings for all 11,309 documents once, then reuse them for every search.")
        if st.button("Build full index", width="stretch"):
            run_build()


if selected is None:
    st.info("Use “Build full index” in the sidebar to prepare your documents.")
    st.stop()

manifest = manifests[selected]
if not manifest["full_corpus"]:
    st.warning(f"Small test index: only {manifest['document_count']:,} documents are available. Use it to try the interface; build the full index to search the complete dataset.")

if view == "Evaluation":
    category = st.radio("Evaluate", ["Answers and citations", "Retrieval"], horizontal=True, key="eval_category")
    if category == "Answers and citations":
        render_answer_evaluation(selected, manifest, get_retriever)
    else:
        render_evaluation(selected, manifest, get_retriever)
    st.stop()

question_file = DATA_DIR / "eval_questions.jsonl"
dev_questions = load_questions("dev") if question_file.is_file() else []
benchmark = {item["question"]: item for item in sorted(dev_questions, key=lambda item: item["question_id"])}


def use_benchmark_question():
    if chosen := st.session_state["benchmark_question"]:
        st.session_state["question"] = chosen
        st.session_state.pop("last_run", None)


with st.sidebar:
    if benchmark:
        with st.expander("Try a question with a reference answer"):
            st.selectbox("Development question", list(benchmark), index=None, key="benchmark_question",
                         placeholder="Choose a question", on_change=use_benchmark_question)
    with st.expander("Search settings"):
        parent_search = manifest.get("backend") == "parent-search"
        answer_model = PARENT_ANSWER_MODEL if parent_search else ANSWER_MODEL
        keyword_label = "Postgres keyword" if manifest.get("backend") == "supabase" else "BM25 keyword"
        mode = st.selectbox("Search method", ["Hybrid", keyword_label, "Vector semantic"])
        balance_label = "Hybrid search balance" if parent_search else "Vector contribution in hybrid search"
        vector_percent = st.slider(balance_label, 0, 100, 25, 5, format="%d%%")
        answer_context = st.selectbox("Context for answering", ["Matched chunks", "Whole documents"],
                                      index=int(parent_search or manifest.get("backend") == "supabase"))
        if parent_search:
            from parent_retrieval import DEFAULT_TOP_K
            top_k = st.number_input("Documents to return", min_value=1, max_value=20, value=DEFAULT_TOP_K)
        else:
            top_k = st.number_input("Chunks to return", min_value=1, max_value=20, value=5)

with st.form("search_form"):
    question = st.text_area("Question", key="question", height=80,
                            placeholder="How do I roll back perf-canary?")
    with st.container(horizontal=True):
        answer_requested = st.form_submit_button("Answer with citations", type="primary",
                                                 help="Send the question and retrieved passages to your signed-in Codex CLI.")
        search_requested = st.form_submit_button("Search documents")
    submitted = answer_requested or search_requested

if submitted:
    if not question.strip():
        st.info("Enter a question before searching.")
    else:
        # Clear old output so a failed/new search never appears to have old results.
        st.session_state.pop("last_run", None)
        try:
            retriever = get_retriever(selected, index_version(selected))
            search_mode = {"Hybrid": "hybrid", keyword_label: "bm25", "Vector semantic": "vector"}[mode]
            answer = None
            answer_error = None
            review = None
            reused_answer = False
            answer_metadata = {}
            context = retriever.tracer.span("question-answering", {"question": question.strip()}) if answer_requested else nullcontext()
            with context as qa_trace:
                started = time.perf_counter()
                with st.spinner("Finding relevant chunks…"):
                    results = retriever.search(question.strip(), search_mode, int(top_k), vector_percent / 100)
                elapsed_ms = (time.perf_counter() - started) * 1000
                search_trace = retriever.last_trace
                if answer_requested:
                    if answer_context == "Whole documents":
                        results = whole_documents(results, retriever.tracer)
                    key = (question.strip(), selected, search_mode, int(top_k), vector_percent, answer_context, parent_search,
                           answer_model, INSTRUCTIONS, REVIEW_INSTRUCTIONS, FINAL_INSTRUCTIONS, tuple(
                        (r["chunk_id"], r["text"], r.get("matched_excerpt")) for r in results
                    ))
                    cached = st.session_state.get("last_cited_answer")
                    if cached and cached["key"] == key:
                        answer = cached["answer"]
                        results, review = cached["results"], cached["review"]
                        answer_metadata = cached.get("metadata", {})
                        reused_answer = True
                        reused_model = answer_metadata.get("answer_model_used", answer_model)
                        with retriever.tracer.span("reuse-verified-answer", {"model_name": reused_model}) as span:
                            span["output"] = {"status": answer["status"]}
                    else:
                        with st.spinner("Writing and checking the answer…"):
                            try:
                                if parent_search:
                                    answer = answer_question(question.strip(), results, retriever.tracer,
                                                             source_spans=True, metadata=answer_metadata)
                                else:
                                    answer = answer_question(question.strip(), results, retriever.tracer)

                                    def follow_up(query):
                                        hits = retriever.search(query, search_mode, int(top_k), vector_percent / 100)
                                        return whole_documents(hits, retriever.tracer) if answer_context == "Whole documents" else hits

                                    answer, results, review = review_answer(question.strip(), answer, results, follow_up, retriever.tracer)
                                st.session_state["last_cited_answer"] = {
                                    "key": key, "answer": answer, "results": results, "review": review,
                                    "metadata": answer_metadata,
                                }
                            except Exception as error:
                                if answer is None:
                                    if not isinstance(error, ValueError):
                                        raise
                                    answer_error = str(error)
                                else:
                                    # A validated first answer remains usable if its review fails.
                                    review = {"action": "unavailable", "reason": str(error)}
                    qa_trace["output"] = {"error": answer_error} if answer_error else {"answer": answer, "review": review}
            trace = qa_trace or search_trace
            trace_url = None
            if retriever.tracer.client:
                try:
                    retriever.tracer.flush()
                    trace_url = retriever.tracer.client.get_trace_url(trace_id=trace.get("langfuse_trace_id"))
                except Exception:
                    st.warning("Search completed, but the Langfuse link is unavailable. Local traces were saved.")
            st.session_state["last_run"] = {
                "question": question.strip(), "mode": mode, "vector_percent": vector_percent,
                "top_k": int(top_k), "index": selected, "results": results,
                "parent_search": parent_search,
                "latency_ms": elapsed_ms, "trace": trace, "trace_url": trace_url,
                "langfuse_configured": retriever.tracer.client is not None,
                "answer_context": answer_context, "review": review, "answer": answer, "answer_error": answer_error, "reused_answer": reused_answer, "answer_model": answer_model, "search_stages": search_trace.get("stages", []),
                **answer_metadata,
            }
        except ValueError as error:
            st.error(str(error))
        except Exception:
            st.error("Search could not complete. Try again or select another index. Check that the index is complete and the source data has not changed.")

run = st.session_state.get("last_run")
if run and run["index"] == selected:
    left, right = st.columns([1, 1], gap="large")
    sources = {}
    with left:
        st.subheader("Answer")
        if run.get("answer_error"):
            st.error(run["answer_error"])
        elif answer := run.get("answer"):
            if run.get("review") and run["review"]["action"] == "unavailable":
                st.caption("Showing the first draft. Its review could not finish.")
            if answer["status"] == "off_topic":
                st.info("I can help with questions about Redwood Inference and its internal documentation.")
            elif answer["status"] == "insufficient":
                st.info("I couldn’t find enough evidence to answer this question.")
            sources = render_cited_answer(answer["claims"], run["results"])
            if answer["status"] == "partial":
                st.write(f"Missing evidence for: {answer['missing']}")
            if reference := benchmark.get(run["question"]):
                with st.expander("Check against the reference answer"):
                    st.markdown(reference["gold_answer"])
                    if len(reference["answer_facts"]) > 1:
                        for fact in reference["answer_facts"]:
                            st.text(f"• {fact}")
        else:
            st.caption("Select Answer with citations to generate an answer.")
    with right:
        st.subheader("Sources")
        render_results(run["results"], sources)
    with st.expander("Run details"):
        st.caption(f"{run['question']} · {run['mode']} · {run['top_k']} requested passages · {run['latency_ms']:,.0f} ms")
        if run["mode"] == "Hybrid":
            if run.get("parent_search"):
                st.caption(f"Hybrid search balance: {run['vector_percent']}%")
            else:
                st.caption(f"{100 - run['vector_percent']}% keyword / {run['vector_percent']}% vector")
        if run.get("answer"):
            st.caption(f"Context: {run.get('answer_context', 'Matched chunks')} · {len(run['results'])} sources")
        if run.get("answer_model") and run.get("answer"):
            st.caption(f"Answer model: {run.get('answer_model_used', run['answer_model'])}" +
                       (" · reused verified answer" if run.get("reused_answer") else ""))
        if review := run.get("review"):
            st.write(f"Review · {review['action']} · {review['reason']}")
            if review.get("rejected_edit") or review.get("rejected_final"):
                st.caption("An edit failed citation validation. The previous cited answer was retained at that step.")
            if review["action"] == "search":
                st.caption(f"Follow-up query · {review['query']} · {len(review['added_sources'])} new sources")
        st.write("**Search stages**")
        names = {"postgres-keywords": "Keyword search · Supabase", "pgvector-cosine": "Question embedding + pgvector search", "bm25": "Keyword search · BM25", "embedding-and-hnsw": "Question embedding + HNSW search", "weighted-rrf": "Combine rankings + select results"}
        stages = run.get("search_stages", run["trace"].get("stages", []))
        for stage in stages:
            skipped = (stage["name"] == "bm25" and run["mode"] == "Vector semantic") or (stage["name"] == "embedding-and-hnsw" and run["mode"] == "BM25 keyword")
            st.write(f"{names.get(stage['name'], stage['name'])}: {'skipped' if skipped else str(stage['latency_ms']) + ' ms'}")
        for stage in run["trace"].get("stages", []):
            if stage["name"] in {"answer-generation", "answer-review", "answer-after-second-search"}:
                st.write(f"{stage['name']} · {stage['latency_ms']} ms")
        st.caption("Search time excludes loading the index and exporting traces.")
        st.write("**Langfuse**")
        if run["trace_url"]:
            st.link_button("Open this trace in Langfuse", run["trace_url"])
            st.caption("A newly exported trace may take a moment to appear.")
        elif run["langfuse_configured"]:
            st.info("Langfuse credentials are configured. Check your Langfuse project for this run; a direct link is unavailable.")
        else:
            st.info("Local tracing is active. Add Langfuse keys to .env to enable remote tracing, then restart the playground.")
        st.caption(f"Local trace ID: {run['trace']['trace_id']}")
        st.download_button("Download this run", json.dumps(run, ensure_ascii=False, indent=2), "retrieval-run.json", "application/json")
