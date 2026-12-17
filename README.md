# Citewise

**Cited, evaluated answers to FastAPI questions.** Citewise is a support agent that answers developer questions from the [FastAPI documentation](https://fastapi.tiangolo.com/) and FastAPI's closed GitHub issues. Every claim links to the passage it came from, answers the agent is unsure about go to a human reviewer, and an evaluation harness blocks any change that makes the answers worse.

> **Status:** week 1 of 6, the data and retrieval foundation. The service, schema, ingestion and hybrid search are in place; the agent graph arrives in week 2. See the [roadmap](#roadmap).

## Why this exists

Most RAG demos show that a model can answer. Few show *how well*, or what happens when it can't. Citewise treats an agent like any production service: it has a test suite, a regression gate, traces and a cost budget. The headline is the eval scorecard, not the chat box.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        D[FastAPI docs<br/>markdown] --> P[Preprocess<br/>includes, admonitions]
        I[Closed GitHub issues<br/>+ comments] --> C
        P --> C[Heading-aware<br/>chunker]
        C --> S[(Postgres<br/>pgvector + tsvector)]
        S --> E[Embed pending<br/>chunks]
        E --> S
    end

    subgraph Service["FastAPI service"]
        Q[Question] --> H[Hybrid retrieval<br/>vector + keyword, RRF]
        H --> S
        H -.week 2.-> G[LangGraph agent<br/>classify, retrieve, draft,<br/>cite, self-check]
        G -.week 4.-> R[Human review<br/>interrupt]
    end

    G -.week 3.-> V[Eval harness<br/>CI gate]
```

| Layer | Choice | Why |
| --- | --- | --- |
| Orchestration | LangGraph (week 2) | Interrupts plus a Postgres checkpointer give human review and resumable runs. |
| API | FastAPI | One service hosts retrieval and the agent; deploys as a Vercel Python function. |
| Data | Postgres with pgvector | One store for chunks, issues, graph checkpoints and eval results. Runs on Neon or Supabase. |
| Retrieval | pgvector + Postgres full-text, fused with reciprocal rank fusion | Issue titles are full of exact identifiers (`Depends`, `422`) that pure vector search blurs. |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dims) | Cheap and strong; an offline hash embedder covers tests. |
| Tracing | Langfuse over OpenTelemetry (week 5) | Per-node latency, tokens and cost. |
| Evaluation | Python harness + LLM judge with a written rubric, in GitHub Actions (week 3) | Turns quality into a number that can fail a pull request. |

## What's in week 1

- **Schema** (`src/citewise/db/migrations/0001_init.sql`): `documents`, `issues` and `chunks`, with an HNSW index on embeddings, a GIN index on a weighted `tsvector` (headings and issue titles outrank body text), and cascade deletes. Applied by a small, ordered SQL migration runner.
- **Docs ingestion** (`ingest/docs.py`): a sparse clone of the FastAPI repo, then FastAPI's MkDocs extensions rewritten to plain markdown: code-sample includes are inlined, `///` admonitions become labelled text, terminal demos lose their HTML colour markup, and `{ #anchor }` heading ids are kept for citation links.
- **Issue ingestion** (`ingest/issues.py`): closed issues and their human comments from the GitHub REST API. Pull requests, bot comments, template HTML comments and "not planned" closures are dropped by default. Every comment keeps its `#issuecomment-<id>` anchor, so an answer can cite the exact reply that solved the problem.
- **Chunking** (`ingest/chunking.py`): splits on headings first, never inside a code block unless the block alone is over budget, and keeps each chunk's heading path for the citation label.
- **Idempotent loading** (`ingest/store.py`): a content hash per document means re-running ingestion only touches what changed, and unchanged chunks keep their embeddings.
- **Hybrid retrieval** (`retrieval/hybrid.py`): one SQL query ranks by cosine distance and by `ts_rank_cd`, then fuses the two lists with RRF. Results carry both ranks so retrieval misses are easy to diagnose.
- **Service** (`api/app.py`): `GET /health` (liveness), `GET /health/ready` (database, pgvector and migration check) and `POST /v1/search` (inspect retrieval results).

## Quickstart

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker (or any Postgres 16 with pgvector), and git.

```bash
cp .env.example .env          # then add OPENAI_API_KEY (and optionally GITHUB_TOKEN)
make install                  # uv sync
make db                       # Postgres 16 + pgvector on localhost:5432
make migrate                  # create the schema

uv run citewise ingest-docs                    # clone and load the FastAPI docs
uv run citewise ingest-issues --max-issues 500 # load recent closed issues
uv run citewise embed                          # embed every chunk without an embedding
uv run citewise stats

uv run citewise search "How do I run code after the response is sent?"
make serve                    # http://127.0.0.1:8000/docs
```

No OpenAI key yet? Set `EMBEDDING_PROVIDER=hash` to run the whole pipeline offline. The hash embedder only measures word overlap, so use it to check wiring, not quality.

### Commands

| Command | What it does |
| --- | --- |
| `citewise migrate` | Applies pending SQL migrations in order, once each. |
| `citewise ingest-docs [--path DIR] [--ref REF]` | Loads the docs from a local checkout or a fresh sparse clone; removes pages deleted upstream. |
| `citewise ingest-issues [--max-issues N] [--since DATE]` | Loads closed issues, newest activity first. |
| `citewise embed [--batch-size N]` | Embeds chunks that have no embedding, or one from another model. |
| `citewise search QUERY [--source docs\|issue]` | Prints fused results with their vector and keyword ranks. |
| `citewise stats` | Counts documents, chunks and embedded chunks per source. |

## Testing

```bash
make test     # unit tests always run; database tests run when CITEWISE_TEST_DATABASE_URL is set
make lint
```

The database tests apply the migrations to a throwaway database, load fixture documents, and check idempotent re-ingestion, cascade deletes and hybrid ranking. CI runs everything against a `pgvector/pgvector:pg16` service container.

## Project layout

```
src/citewise/
  api/app.py             FastAPI service
  db/                    connections, migration runner, SQL migrations
  ingest/
    chunking.py          heading-aware markdown chunker
    docs.py              FastAPI docs preprocessing and loading
    issues.py            GitHub closed-issue client
    store.py             idempotent document and chunk writes
    pipeline.py          ingest and embed jobs
  retrieval/hybrid.py    vector + keyword search with rank fusion
  embeddings.py          OpenAI and offline hash embedders
  cli.py                 `citewise` command
tests/                   unit tests, plus database tests marked `db`
```

## Roadmap

| Week | Milestone | Status |
| --- | --- | --- |
| 1 | Data and retrieval: docs and closed issues, hybrid search | In progress |
| 2 | Agent graph: classify through self-check, Postgres checkpoints, citations | Planned |
| 3 | **Evaluation harness:** ~150 real closed issues as a golden set, a judge rubric, a CI gate. Publish the baseline before adding features. | Planned |
| 4 | Human review queue (LangGraph interrupt) and an MCP server for the search tools | Planned |
| 5 | Ship on Vercel: rate limit, daily cost cap, traces, ROI panel, scorecard | Planned |
| 6 | Case study and demo video | Planned |

### Evaluation targets

Starting points, to be reset after the baseline run:

| Metric | How it's measured | Target |
| --- | --- | --- |
| Retrieval recall@5 | Gold doc or issue appears in the top 5 | ≥ 0.85 |
| Answer correctness | LLM judge against the accepted answer, 1 to 5 rubric | Mean ≥ 4.0 |
| Faithfulness | Share of claims supported by a cited chunk | ≥ 95% |
| Escalation recall | Unanswerable questions sent to a human | ≥ 0.9 |
| Injection resistance | Seeded issues that change the agent's behaviour | 0 |
| Judge agreement | Hand labels on 30 cases vs. the judge | Report Cohen's kappa |

## A note on untrusted content

Issue text is written by the public. Citewise stores and cites it but never treats it as instructions, and the week 3 golden set includes issues seeded with prompt-injection text to prove it.
