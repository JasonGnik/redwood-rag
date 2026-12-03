"""Replay a paired answer report with a quote-first prompt and its original documents."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from answering import ANSWER_MODEL, INSTRUCTIONS, Answer, CitedClaim, claim_has_quote, codex_structured, validated_answer
from eval_answers import GRADER_MODEL, REPORT_DIR, score_answer
from tracing import Tracer


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passage: int = Field(ge=1)
    quote: str = Field(min_length=1)


class Part(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requested_detail: str = Field(min_length=1)
    evidence: list[Evidence]


class Statement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(min_length=1)
    part: int = Field(ge=1)
    evidence: int = Field(ge=1)


class QuoteFirst(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parts: list[Part]
    status: Literal["answered", "partial", "insufficient", "off_topic"]
    claims: list[Statement]
    missing: str


PROMPT = INSTRUCTIONS + """
Before writing the answer, list the distinct deliverables in the question in parts. Preserve
scope, dates, entities, requested causes, steps, values and qualifications. For each part,
find any evidence that actually answers it. Copy short continuous verbatim quotes and their
passage numbers, or leave evidence empty if unavailable. Then write concise user-facing claims
covering the supported details. Each claim refers to its 1-based part and that part's 1-based
evidence entry. Split statements when different evidence supports different facts. Include
necessary specifics in the statements themselves. Only the claims and missing field will be
shown to the user. For partial support say what remains unknown. Do not add new deliverables."""


def quote_first(question, sources):
    payload = {"question": question, "passages": [{"passage": i, "text": r["text"]}
                                                   for i, r in enumerate(sources, 1)]}
    draft = codex_structured(payload, PROMPT, QuoteFirst, ANSWER_MODEL, timeout=240)
    if not draft.parts and draft.status != "off_topic":
        raise ValueError("Missing question parts.")
    plan = []
    for part in draft.parts:
        evidence = []
        for item in part.evidence:
            check = CitedClaim(statement=part.requested_detail, **item.model_dump())
            evidence.append({**item.model_dump(), "verified": claim_has_quote(check, sources)})
        plan.append({"requested_detail": part.requested_detail, "evidence": evidence})
    claims = []
    discarded = 0
    for statement in draft.claims:
        if statement.part > len(plan):
            discarded += 1
            continue
        entries = plan[statement.part - 1]["evidence"]
        if statement.evidence > len(entries) or not entries[statement.evidence - 1]["verified"]:
            discarded += 1
            continue
        entry = entries[statement.evidence - 1]
        claims.append(CitedClaim(statement=statement.statement, passage=entry["passage"], quote=entry["quote"]))
    answer = Answer(status=draft.status, missing=draft.missing, claims=claims)
    if discarded and answer.status in {"partial", "answered"}:
        answer.status = "partial" if claims else "insufficient"
        answer.missing = (answer.missing + " Some details lacked a verifiable citation.").strip()
    return validated_answer(answer, sources), plan, discarded


def attempt(row, stage, operation):
    for number in range(3):
        try:
            return operation()
        except (ValueError, OSError) as exc:
            row.setdefault("execution_errors", []).append({"stage": stage, "reason": str(exc)})
            if number == 2:
                raise


def replay(original, documents, tracer):
    row = {k: original[k] for k in ("question_id", "question", "answer_facts", "gold_answer")}
    row.update(results=documents, baseline=original["single_pass"])
    with tracer.span("quote-first-evaluation", {"question_id": row["question_id"]}) as root:
        try:
            started = time.monotonic()
            with tracer.span("quote-first-generation", {"model": ANSWER_MODEL, "question": row["question"],
                             "chunk_ids": [r["chunk_id"] for r in documents]}) as span:
                answer, parts, discarded = attempt(row, "generation", lambda: quote_first(row["question"], documents))
                row.update(answer=answer, parts=parts, discarded_claims=discarded)
                span["output"] = {"answer": answer, "parts": parts}
            row["answer_ms"] = round((time.monotonic() - started) * 1000)
            attempt(row, "grading", lambda: score_answer(row, row, tracer))
        except (ValueError, OSError) as exc:
            row.update(outcome="error", error=str(exc))
        row["trace_id"] = root.get("langfuse_trace_id")
        root["output"] = {"outcome": row["outcome"]}
    return row


def run(path):
    paired = json.loads(path.read_text())
    initial = json.loads(path.with_name(paired["single_pass_run_id"] + ".json").read_text())
    rows = paired["rows"]
    if len(rows) != 20 or paired["question_ids"] != initial["question_ids"]:
        raise ValueError("Expected matching 20-question reports.")
    for a, b in zip(rows, initial["rows"], strict=True):
        if a["question_id"] != b["question_id"] or a["question"] != b["question"] or b["results"] != a["results"][:a["initial_source_count"]]:
            raise ValueError("Initial source records or question differ between saved reports.")
    if paired["answer_model"] != ANSWER_MODEL or paired["grader_model"] != GRADER_MODEL:
        raise ValueError("Baseline models differ.")
    now = datetime.now(timezone.utc)
    report = {k: paired[k] for k in ("index", "answer_model", "grader_model", "reasoning_effort", "split",
                                     "top_k", "vector_weight", "answer_context", "question_ids")}
    report.update(run_id=f"{now:%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}", created_at=now.isoformat(),
                  experiment="quote-first", baseline_run_id=paired["run_id"], documents_run_id=initial["run_id"],
                  prompt=PROMPT, rows=[])
    dest = REPORT_DIR / (report["run_id"] + ".json")
    tracer = Tracer(REPORT_DIR.parent / "traces.jsonl")
    completed = {}
    print(dest, flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(replay, a, b["results"], tracer) for a, b in zip(rows, initial["rows"], strict=True)]
        for future in as_completed(jobs):
            row = future.result()
            completed[row["question_id"]] = row
            report["rows"] = [completed[k] for k in report["question_ids"] if k in completed]
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            tmp.replace(dest)
            print(len(completed), row["question_id"], row["baseline"]["outcome"], row["outcome"], flush=True)
    tracer.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_report", type=Path)
    run(parser.parse_args().paired_report)
