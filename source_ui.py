"""Render numbered claims and their highlighted sources."""

import re
from html import escape

import streamlit as st


def render_cited_answer(claims, results):
    sentences = []
    sources = {}
    for claim in claims:
        rank = claim["passage"]
        quote = claim["quote"].strip()
        quotes = sources.setdefault(rank, [])
        if quote not in quotes:
            quotes.append(quote)
        target = f"passage-{rank}-quote-{quotes.index(quote) + 1}"
        statement = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", escape(claim["statement"].strip()))
        title = escape(results[rank - 1]["title"], quote=True)
        sentences.append(
            f'{statement}<sup><a href="#{target}" target="_self" '
            f'aria-label="Source {rank}: {title}" title="{title}">[{rank}]</a></sup>'
        )
    if sentences:
        st.html('<p class="cited-answer">' + " ".join(sentences) + '</p>')
    return sources


def highlighted_text(text, quotes, rank):
    # Match the same whitespace variations accepted by the citation validator.
    # Split at quote boundaries so even overlapping quotes retain distinct targets.
    spans = []
    anchors = {}
    for i, quote in enumerate(quotes, 1):
        pattern = r"\s+".join(re.escape(word) for word in quote.split())
        match = re.search(pattern, text) if pattern else None
        if match:
            start, end = match.span()
            spans.append((start, end))
            anchors.setdefault(start, []).append(f"passage-{rank}-quote-{i}")
    bounds = sorted({0, len(text), *(offset for span in spans for offset in span)})
    parts = []
    for start, end in zip(bounds, bounds[1:]):
        for target in anchors.get(start, []):
            parts.append(f'<span id="{target}" class="quote-target" tabindex="-1"></span>')
        part = escape(text[start:end])
        if any(left <= start < right for left, right in spans):
            part = f"<mark>{part}</mark>"
        parts.append(part)
    return "".join(parts)


def render_results(results, sources):
    cards = []
    for rank in [*sources, *(n for n in range(1, len(results) + 1) if n not in sources)]:
        source = results[rank - 1]
        body = highlighted_text(source["text"], sources.get(rank, []), rank)
        scores = [f'Fusion {source["score"]:.5f}']
        if source.get("keyword_score") is not None:
            scores.append(f'Postgres text rank {source["keyword_score"]:.3f}')
        if source.get("matched_chunk_id"):
            scores.append("Best matching chunk " + escape(source["matched_chunk_id"]))
        if source["bm25_score"] is not None:
            scores.append(f'BM25 {source["bm25_score"]:.2f}')
        if source["vector_distance"] is not None:
            scores.append(f'Cosine distance {source["vector_distance"]:.3f}')
        cards.append(
            f'<details class="source-card" {"open" if rank in sources or (not sources and rank == 1) else ""}>'
            f'<summary>[{rank}] {escape(source["title"])}</summary>'
            f'<small>{escape(source["source_type"].upper())} · {escape(source["chunk_id"])}</small>'
            f'<div class="source-body">{body}</div>'
            f'<details><summary>Scores and offsets</summary><small>{" · ".join(scores)} · '
            f'Characters {source["char_start"]}–{source["char_end"]}</small></details></details>'
        )
    if cards:
        st.html('<div class="source-list">' + "".join(cards) + '</div>')
    else:
        st.caption("No matching passages.")
