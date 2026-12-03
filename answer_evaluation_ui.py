"""Review a saved answer evaluation or run it again from the playground."""

import json
from pathlib import Path
from statistics import median

import streamlit as st

from supabase_store import index_version
from eval_answers import ANSWER_MODEL, GRADER_MODEL, REPORT_DIR, run_answer_eval


def pass_comparison(label, before, after):
    gained = sum(a == "fail" and b == "pass" for a, b in zip(before, after, strict=True))
    lost = sum(a == "pass" and b == "fail" for a, b in zip(before, after, strict=True))
    return f"{label} **{after.count('pass')}/{len(after)}** · {gained} gained · {lost} lost"


def render_answer_evaluation(selected, manifest, get_retriever):
    st.subheader("Answer evaluation")
    if not manifest["full_corpus"]:
        st.info("Select the full-corpus index to evaluate answers.")
        return
    st.caption(f"New runs use {ANSWER_MODEL} for drafting, evidence review, follow-up queries, and independent grading.")
    context = st.selectbox("Context for evaluation", ["Matched chunks", "Whole documents"],
                           index=int(manifest.get("backend") == "supabase"))
    if st.button("Run 20-question answer evaluation", help="Compare the first draft with the reviewed answer on the same questions."):
        bar = st.progress(0, text="Retrieving passages and starting Codex…")
        try:
            retriever = get_retriever(selected, index_version(selected))
            run_answer_eval(retriever, lambda done, total, key, outcome:
                            bar.progress(done / total, text=f"{done}/{total} · {key} · {outcome}"),
                            full_documents=context == "Whole documents")
        except Exception as exc:
            st.error(f"Evaluation stopped: {exc}")
    paths = sorted(REPORT_DIR.glob("*.json"), reverse=True)
    if not paths:
        st.info("Run an evaluation to see graded answers.")
        return
    path = st.selectbox("Saved run", paths, format_func=lambda p: p.stem)
    report = json.loads(path.read_text())
    if report["index"] != manifest:
        st.caption(f"Historical report from {report['index'].get('backend', 'local Chroma')}.")
    st.caption(f"Saved run · Answers: {report['answer_model']} · Grader: {report['grader_model']} · Top {report['top_k']} chunk hits · {report.get('answer_context', 'Matched chunks')}")
    if report.get("regraded_from"):
        st.caption(f"Regraded the saved answers and passages from {report['regraded_from']}.")
    rows = report["rows"]
    passed = sum(r["outcome"] == "pass" for r in rows)
    failed = sum(r["outcome"] == "fail" for r in rows)
    errors = len(rows) - passed - failed
    st.write(f"**{passed} passed · {failed} failed · {errors} execution errors**")
    quote_first = report.get("experiment") == "quote-first"
    if quote_first:
        st.write("**Quote-first replay** · Original question and saved first-search documents")
        comparisons = []
        for r in rows:
            if r["outcome"] == "error":
                continue
            before, after = r["baseline"], r["grade"]
            previous = sum(f["verdict"] == "covered" for f in before["grade"]["facts"])
            current = sum(f["verdict"] == "covered" for f in after["facts"])
            comparisons.append({"Question": r["question_id"], "Baseline": before["outcome"],
                                "Quote-first": r["outcome"], "Facts before": previous, "Facts after": current,
                                "Facts required": len(after["facts"])})
        if comparisons:
            st.table(comparisons)
    paired = [r for r in rows if "single_pass" in r and r["outcome"] != "error"]
    if paired:
        initial = [r["single_pass"]["outcome"] for r in paired]
        before_review = [r.get("verified_draft", r["single_pass"])["outcome"] for r in paired]
        final = [r["outcome"] for r in paired]
        st.write(f"Single pass **{initial.count('pass')}/{len(paired)}**")
        verification_times = [r["verification_ms"] for r in paired if "verification_ms" in r]
        if verification_times:
            st.write(pass_comparison("After citation verification", initial, before_review))
            st.caption(f"Median citation verification time {median(verification_times)/1000:.1f} s")
        legacy_replay = report.get("single_pass_run_id") and not verification_times
        label = "After replay" if legacy_replay else "With review"
        st.write(pass_comparison(label, before_review, final))
        searches = sum(r["review"]["action"] == "search" for r in paired)
        timing = "replay" if legacy_replay else "review and follow-up"
        st.caption(f"{searches} follow-up searches · Median {timing} time {median(r['review_ms'] for r in paired)/1000:.1f} s")
    recovered = sum(bool(r.get("initial_attempt_error") or r.get("retried_execution_error")) for r in rows)
    if recovered:
        st.caption(f"{recovered} questions required a retry after a CLI or output-validation error. "
                   "Reported answer times cover the completed attempts.")
    if comparison := report.get("baseline_comparison"):
        st.caption(f"Local whole-document baseline: {comparison['passes']}/{len(rows)} · "
                   f"New passes: {', '.join(comparison['gained']) or 'none'} · "
                   f"Previous passes now failing: {', '.join(comparison['lost']) or 'none'}")
    if len(rows) < len(report["question_ids"]):
        st.info(f"Partial run: {len(rows)} of {len(report['question_ids'])} results saved.")
    st.caption("A pass requires all expected facts, a supported citation for each claim, and no additional material errors.")
    graded = [r for r in rows if "grade" in r]
    correct = sum(r["correct"] for r in graded)
    supported = sum(r["citations_supported"] is True for r in graded)
    cited = sum(r["citations_supported"] is not None for r in graded)
    if graded:
        st.caption(f"Complete and correct: {correct}/{len(graded)} · All claims supported: {supported}/{cited} answers with citations")
    audited = [r for r in graded if r.get("evidence_audit")]
    if audited:
        auditor = report.get("evidence_auditor_model", report["grader_model"])
        hits = sum(bool(r["matched_documents"]) for r in audited)
        sufficient = sum(all(f["coverage"] == "full" for f in r["evidence_audit"]) for r in audited)
        missed = [e["coverage"] for r in audited for f, e in zip(r["grade"]["facts"], r["evidence_audit"])
                  if f["verdict"] != "covered"]
        source_label = "retrieved documents" if report.get("answer_context") == "Whole documents" else "five passages"
        with st.expander("Where the evidence was lost", expanded=True):
            if report.get("audit_scope") == "failed answers":
                groups = {"Missing source evidence": 0, "Answer missed available evidence": 0, "Both": 0,
                          "Citation or other accuracy issue": 0}
                for result in audited:
                    coverage = {a["coverage"] for f, a in zip(result["grade"]["facts"], result["evidence_audit"])
                                if f["verdict"] != "covered"}
                    if coverage:
                        label = ("Both" if len(coverage) > 1 else "Answer missed available evidence") if "full" in coverage else "Missing source evidence"
                        groups[label] += 1
                    else:
                        groups["Citation or other accuracy issue"] += 1
                st.write(" · ".join(f"{label}: {count}" for label, count in groups.items()))
                st.caption(f"Evidence audited for {len(audited)} of {failed} failed answers.")
            st.write(f"At least one expected document appeared for **{hits}/{len(audited)}** questions. "
                     f"{auditor} found full support for every required fact in the {source_label} for **{sufficient}/{len(audited)}**.")
            st.write(f"Of {len(missed)} missed or contradicted facts, **{missed.count('full')}** had full evidence, "
                     f"**{missed.count('partial')}** had partial evidence, and **{missed.count('absent')}** had none.")
            st.caption(f"A separate {auditor} call checked the source text without seeing the generated answer. Each supporting excerpt was matched to the original text.")
    times = [r["answer_ms"] / 1000 for r in rows if "answer_ms" in r]
    if times and quote_first:
        st.caption(f"Median quote-first generation time {median(times):.1f} s · Saved documents reused")
    elif times:
        st.caption(f"Median answer time {median(times):.1f} s · "
                   f"Median retrieval time {median(r['retrieval_ms'] for r in rows if 'retrieval_ms' in r) / 1000:.2f} s")
    choice = st.radio("Show", ["Failures and errors", "All questions"], horizontal=True)
    shown = [r for r in rows if choice == "All questions" or r["outcome"] != "pass"]
    for row in shown:
        with st.expander(f"{row['question_id']} · {row['question']}"):
            if quote_first and row.get("parts"):
                st.write(f"**Baseline** · {row['baseline']['outcome']} · {row['baseline']['grade']['summary']}")
                if "grade" in row:
                    changes = [(fact, before["verdict"], after["verdict"])
                               for fact, before, after in zip(row["answer_facts"], row["baseline"]["grade"]["facts"],
                                                             row["grade"]["facts"], strict=True)
                               if before["verdict"] != after["verdict"]]
                    for fact, before, after in changes:
                        st.text(f"{before} → {after} · {fact}")
                with st.expander("Question parts and selected quotes"):
                    for part in row["parts"]:
                        st.write(part["requested_detail"])
                        if not part["evidence"]:
                            st.caption("No supporting quote selected")
                        for entry in part["evidence"]:
                            st.text(f"[{entry['passage']}] {entry['quote']}" +
                                    ("" if entry["verified"] else " (quote failed validation)"))
            if retried := row.get("retried_execution_error") or row.get("initial_attempt_error"):
                st.caption(f"Earlier attempt · {retried}")
            if "audit_error" in row:
                st.warning(f"Evidence audit unavailable · {row['audit_error']}")
            if "error" in row:
                st.error(row["error"])
            if review := row.get("review"):
                stages = [f"First draft **{row['single_pass']['outcome']}**"]
                if verified := row.get("verified_draft"):
                    stages.append(f"After citation verification **{verified['outcome']}**")
                stages.append(f"Review **{review['action']}**")
                st.write(" · ".join(stages))
                st.write(review["reason"])
                if row["single_pass"]["outcome"] != row["outcome"]:
                    st.caption(f"First-draft grade · {row['single_pass']['grade']['summary']}")
                if review.get("rejected_edit") or review.get("rejected_final"):
                    st.caption("An edit failed citation validation. The previous cited answer was retained at that step.")
                if review["action"] == "search":
                    st.caption(f"Follow-up query · {review['query']} · {len(review['added_sources'])} new sources")
            if row.get("expected_documents"):
                gold = row["expected_documents"]
                matched = row["matched_documents"]
                st.caption(f"Expected sources retrieved: {len(matched)}/{len(gold)}")
                if missing_titles := row.get("missing_source_titles"):
                    st.write("Missing expected sources")
                    for title in missing_titles:
                        st.text(title)
            if grade := row.get("grade"):
                st.write(f"**{row['outcome'].capitalize()}** · {grade['summary']}")
                if report.get("audit_scope") == "failed answers" and row.get("evidence_audit"):
                    misses = [a["coverage"] for f, a in zip(grade["facts"], row["evidence_audit"])
                              if f["verdict"] != "covered"]
                    available = misses.count("full")
                    if available:
                        st.write(f"The answer model had full evidence for {available} missed or contradicted fact(s).")
                    if len(misses) > available:
                        st.write(f"The retrieved documents had incomplete evidence for {len(misses) - available} missed or contradicted fact(s).")
                    if not misses:
                        st.write("All required facts were covered. See the citation and accuracy checks below.")
                covered = sum(f["verdict"] == "covered" for f in grade["facts"])
                supported_count = sum(c["verdict"] == "supported" for c in grade["citations"])
                st.caption(f"Required facts covered: {covered}/{len(grade['facts'])} · "
                           + (f"Citations supported: {supported_count}/{len(grade['citations'])}" if grade["citations"] else "No claims cited"))
                for fact in grade["facts"]:
                    if fact["verdict"] != "covered":
                        st.text(f"{fact['verdict'].capitalize()}: {row['answer_facts'][fact['number'] - 1]}\n{fact['reason']}")
                        if audit := row.get("evidence_audit"):
                            evidence = audit[fact["number"] - 1]
                            st.write(f"Evidence in the retrieved context: **{evidence['coverage']}**. {evidence['reason']}")
                            for item in evidence["evidence"]:
                                st.text(f"[{item['passage']}] {item['quote']}")
                for check in grade["citations"]:
                    if check["verdict"] != "supported":
                        claim = row["answer"]["claims"][check["number"] - 1]
                        st.text(f"Unsupported citation [{claim['passage']}]: {claim['statement']}\n{check['reason']}")
                for issue in grade["other_errors"]:
                    st.text(issue)
            if answer := row.get("answer"):
                st.write(f"**Generated answer** · {answer['status']}")
                for claim in answer["claims"]:
                    rank = claim["passage"]
                    st.text(f"{claim['statement']} [{rank}]")
                    with st.expander(f"[{rank}] {row['results'][rank - 1]['title']}"):
                        st.text(claim["quote"])
                        st.text(row["results"][rank - 1]["text"])
                if answer["missing"]:
                    st.text(f"Missing evidence for: {answer['missing']}")
            st.write("**Reference answer**")
            st.markdown(row["gold_answer"])
    if not shown:
        st.caption("No failures or execution errors in the saved results.")
    with st.expander("Run settings"):
        st.json({k: report[k] for k in ("created_at", "answer_model", "grader_model", "reasoning_effort",
                                         "top_k", "vector_weight", "index")})
        st.download_button("Download graded answers", path.read_bytes(), path.name, "application/json")
