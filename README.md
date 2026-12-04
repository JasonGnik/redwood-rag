# FirstAgent

A plain Python search and cited Q&A playground for the fictional company Redwood
Inference. The browser’s **Answer with citations** button sends the question and
retrieved passages to `codex exec` using the local CLI’s ChatGPT sign-in and Codex
usage. Check `codex login status` or use `codex login` to sign in. The default
retrieves five chunk hits and loads their distinct whole documents on Supabase. Click a numbered citation in the answer to jump to its supporting quote and
highlighted text in the Sources panel. In the sidebar, open **Try a question with a reference answer** to load a
development question. After generation, compare the answer with the benchmark
facts and check its citations. The live answer and review calls have access to the question and retrieved evidence. The app checks that the quoted text occurs in the cited passage.
Off-topic and insufficient-evidence responses have no generated claims.
Partial answers identify what evidence is missing. The Chroma and Supabase
retrieval modes can search without Codex. With Langfuse configured,
answer generation and retrieval appear under the same Q&A trace.

## Hosted corpus

The playground uses the FirstAgent project on Supabase when `FIRSTAGENT_BACKEND=supabase`.
Open **Open Supabase tables** in the sidebar to inspect `documents` and `chunks`.
Each chunk links to the original by `source_row`. The chunk table holds text,
character offsets, and 384-dimensional pgvector half-precision embeddings.
Four embedded NUL characters in two source records are represented by the visible ␀ glyph
in Postgres. This substitution preserves character offsets. The originals remain in the import files.

Hosted search uses a PostgreSQL full-text OR filter over the query terms that each
occur in at most 10% of chunks. It falls back to the least frequent known query
term for queries with only common terms. BM25 scores candidates against the full
query. Vector search computes exact cosine on the existing half-precision vectors.
Hybrid search takes up to 300 keyword hits and 50 vector hits, combines normalized
whole-document BM25 with normalized chunk cosine, and returns the best chunk for
each ranked source record. The app embeds the question locally with MiniLM. A read-only
server-side role accesses the tables over TLS. The local app and existing Langfuse
integration record the remote search stages, source IDs, context selection, and answers.
The local files and Chroma index remain available for repeatable baseline comparisons.

Set `FIRSTAGENT_SEMANTIC_RERANK=1` in `.env` to enable semantic reranking for hosted
hybrid search. It retrieves up to 1,800 keyword hits and 500 cosine hits, then
sends the question, titles, and opening excerpts of the top 160 source records
to the signed-in Codex CLI. Codex selects up to five sources. A high-scoring
hybrid leader can keep the fifth slot if Codex omits it. Hybrid order fills open
slots and serves as the fallback if the CLI is unavailable. Each hit keeps its
matched chunk and hybrid score. This adds a model call to hosted hybrid search,
including retrieval evaluations.

By default, hosted hybrid answers use the complete documents behind the five ranked
chunks. The answer model also receives each matched excerpt as a pointer to the
relevant section of its document.
**Search settings → Context for answering** and **Evaluation → Context for evaluation**
also support the matched chunks. Reports retain their backend and context settings.
To repeat a migration, `import_supabase.py` resumes the local baseline import using the
private `FIRSTAGENT_SUPABASE_REF`, `FIRSTAGENT_SUPABASE_HOST`, admin database password
and reader password configured in `.env`. The admin password is used only for migration.

## Run it

For the browser interface, double-click **Start Playground.command** in this
folder. It starts the local server quietly and opens the playground in your
browser. Reopening the launcher reuses the running server. Runtime logs go to
`data/playground.log`. The app listens only on your computer (`127.0.0.1`).

The playground lets you ask questions, switch search methods, adjust hybrid
weights and result count, read retrieved chunks, inspect timings, download a run,
and open its Langfuse trace. It clearly labels partial test indexes. Use **Build
full index** in the sidebar to embed the complete corpus with visible progress.
Keep the page open while a build runs; interrupted attempts are kept separate
from completed indexes. Restart the server after changing Langfuse credentials.

To stop the background server, use the PID recorded in
`data/playground_server.json`. The launcher starts it again next time.

The underlying CLI is also available:

Use Python 3.12: the Chroma embedding runtime does not currently install in this
project's previous Python 3.15 environment. The compatible environment is `.venv`;
the previous environment was preserved as `.venv-python315-backup`.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python agent.py
```

For local baseline mode, run `python build_index.py` to create an index. Building it downloads the local MiniLM embedding model on its first run.
Embedding all documents can take a while. Once built, the index stays on disk and
is reused for searches. No embedding API key, database account, or server is needed.
If VS Code asks for an interpreter, select this project's `.venv/bin/python`.

You can also ask a single question:

```bash
python agent.py "How long is the runbook author certification valid?"
```

## What is stored where?

- `data/docs.parquet`: original Jira and Confluence documents.
- `data/eval_questions.jsonl`: questions, reference answers, and relevant document IDs.
- `data/index/chunks.jsonl`: original chunk text, document IDs, titles, and character offsets.
- `data/index/chroma/`: Chroma's persistent local vector database and HNSW index.
- `data/index/manifest.json`: corpus fingerprint and indexing settings.
- `data/traces.jsonl`: questions, candidate scores/distances, final chunks, and stage timings.

`download_data.py` prepares the source data. `build_index.py` chunks and embeds it.
`retrieval.py` implements search. `agent.py` lets you try search from the terminal.
`eval_retrieval.py` measures search quality. `tracing.py` records what happened.
`explore_data.py` is just the original data inspection script.
`test_retrieval.py` checks chunk coverage, overlap, token limits, and fusion weights;
run those checks with `python -m unittest -v`.

## Local baseline retrieval settings

The local embedding model is `sentence-transformers/all-MiniLM-L6-v2`, running via
Chroma's default ONNX embedding function. It is a small baseline model, not a
claim about the best possible embedding quality.

- Chunk body: up to 200 model tokens, with 40 tokens of overlap (20%).
- Title: prepended to each chunk, capped at 40 tokens for embedding.
- Semantic search: HNSW with cosine distance.
- Keyword search: BM25 over the same chunks, rebuilt in memory at program startup.
- Candidate pool: up to 50 chunks from each search.
- Fusion: weighted reciprocal rank fusion, `0.75 / (60 + BM25 rank)` plus
  `0.25 / (60 + vector rank)`. A missing candidate contributes zero for that search.
- Output: top five chunks. Several chunks may belong to the same document.

The weights affect rank contributions; they do not specify the fraction of results
from each search. Raw BM25 scores and cosine distances are not added together.
No query rewriting, retrieval filters, learned reranker, or tool-selection loop yet.
Document IDs and offsets are retained for citations and evaluation.

## Local parent search

Prepare this index using the existing MiniLM export directory with
`chunk_embeddings.npy`, `chunk_meta.jsonl`, `chunks.jsonl`, and the MiniLM `onnx/` directory.
Use the same `data/docs.parquet` used for that export.

```bash
python prepare_parent_index.py --vectors-dir ../vector-proxy --index-dir data/parent-index
python agent.py --index-dir data/parent-index --top-k 12 "How do I roll back perf-canary?"
python eval_answers.py --index-dir data/parent-index
python eval_answers.py --index-dir data/parent-index --all-dev
```

Preparation copies the existing chunk vectors and computes BGE vectors for the
document titles and openings. It downloads two pinned ONNX models from Hugging
Face. Use an x86 CPU with AVX2 for the quantized reranker. Hybrid search expands
the query, combines SQLite FTS5 and dense candidates, and reranks passages before
selecting distinct source records. The playground lists the index in its local
index selector. It answers from whole records using Sol and falls back to Luna
when the primary generation fails. Evaluation grades the citations and facts
with Luna and the existing development rubric. Both commands save row-level
reports to `data/answer_evaluations/`. The prepared index is the default when
no Supabase backend or explicit index is selected.

## Evaluate before tuning

In the playground, choose **Evaluation** in the sidebar. The saved results table
compares all three methods. Review misses or partial matches, inspect expected
documents and reference answers, and expand the actual retrieved chunks. The
reference answers are for review only; retrieval receives just the question.
Use **Run development evaluation** to test new weights or result counts with a
progress bar. This view never runs the held-out test questions.

```bash
python eval_retrieval.py
python eval_retrieval.py --vector-weight 0.5
```

Each run compares keyword-only, vector-only, and hybrid retrieval on the same development
questions. Reports include per-question results and are saved under `data/`.
The latest report stays at `data/retrieval_eval_dev.json`; timestamped runs and
previous reports are preserved under `data/evaluations/`.

The 130 questions are split deterministically into 104 development questions and
26 held-out test questions. Tune on development questions. After choosing settings:

```bash
python eval_retrieval.py --split test
```

Metrics use the top five retrieved chunks mapped back to their original document IDs:

- Hit rate: fraction of questions with at least one relevant document retrieved.
- Document recall: fraction of expected document IDs retrieved, averaged by question.
- MRR: reciprocal rank of the first relevant chunk, averaged by question.

These are document-level labels: finding any chunk from a relevant document counts
as a document hit, even if that chunk lacks the answer. Inspect the returned text
for failures and eventually label supporting passages. Gold answers never enter
the index or search query. Timing includes query embedding on vector paths; first
queries can be slower, so treat these latency figures as diagnostic, not a benchmark.

For a quick installation check, build a separate partial index:

```bash
python build_index.py --index-dir data/smoke_index --limit 10
python agent.py --index-dir data/smoke_index "deployment rollback"
```

Partial indexes are rejected by the evaluation CLI. A build never overwrites a
completed index directory. For another build, choose a new `--index-dir` and pass
that directory to search and evaluation too. To continue an interrupted build:

```bash
python build_index.py --resume
```

Resume verifies that every source chunk still matches, then embeds only missing
chunks. Changed source text or chunk settings require a new index directory.
Chunk IDs include a source-row number because two document IDs in the original
dataset are reused for different records; all source records are preserved.

## Optional Langfuse tracing

Local traces work immediately. To send the same retrieval stages to Langfuse,
create a Langfuse project and paste its credentials into the project's `.env`:

```dotenv
LANGFUSE_PUBLIC_KEY="your-project-public-key"
LANGFUSE_SECRET_KEY="your-project-secret-key"
LANGFUSE_BASE_URL="https://us.cloud.langfuse.com"
```

Use the URL for the region where your project lives. These credentials enable
uploading questions and retrieved text to that project. Without them, nothing is
sent to Langfuse. The code automatically loads `.env`, which is ignored by Git.
Existing exported environment variables take precedence over values in the file.
Run `python agent.py` after saving your keys.

### Grade generated answers

In **Evaluation → Answers and citations**, run or inspect the fixed 20-question development sample.
The CLI equivalent is `python eval_answers.py`. This uses the first 20 questions of the
seed-42 shuffled development split. Each answer uses the playground’s top five hybrid
chunk hits (75% keyword, 25% vector). GPT-5.6 Luna at low reasoning effort drafts
the answer and reviews it against the original question and evidence. The reviewer
can accept, revise using the current sources, or issue one focused query. When
the follow-up finds new sources, Luna writes a final answer using the combined
evidence. Source numbers stay stable across the two searches.
The evaluation pairs each first draft with its reviewed answer. An independent
Luna call grades each version, reusing the grade for an identical answer.
Only offline grading and the failed-answer evidence audit see benchmark facts.
The audit checks which facts the retrieved text actually supports. The grader uses the reference answer. It checks each fact
and checks each claim against the source it cites. A pass requires complete
correctness and supported citations. Execution errors appear separately.
Each run saves its settings, questions, evidence, generated answers, and verdicts
under `data/answer_evaluations/`. Progress is saved after each graded question.
The evaluation generates fresh answers. Interactive use can reuse the last
verified answer in the session for identical question, passages, model, and instructions.

### Latest orchestration experiment

On the same 20 development questions with Supabase whole-document context, the
Luna first draft passed 7/20 and the bounded review loop passed 8/20. A separate
quote-first replay used the exact saved first-search documents and passed 5/20.
It gained one pass and lost three compared with the first draft. Required facts
covered fell from 68/117 to 64/117. Two regressions covered every required fact
but paired a claim with a quote that supported only part of it.

The playground uses the bounded review loop. Its entry points are the search
form in `app.py` and `review_answer` in `answering.py`. The quote-first prompt is
an offline experiment in `eval_quote_first.py`. To replay it from the original
workspace, activate the project environment and run:

```sh
python eval_quote_first.py data/answer_evaluations/20261203T182604Z_23c1510b.json
```

That replay reads both the paired report above and its referenced initial
report, `20261203T182309Z_b4703110.json`, from the same directory. A fresh
clone needs those two local files to reproduce this exact comparison. The
completed quote-first report is `20261203T192716Z_6495d3e7.json` in that directory.
