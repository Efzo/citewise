# Citewise

**Cited, evaluated answers from official framework docs.** Citewise is a support agent for developers: pick a framework (FastAPI, NestJS, Next.js, TypeScript, Spring Boot or Django, plus any docs you add from a link), ask a question, and get an answer drawn only from that framework's official documentation (plus closed GitHub issues for FastAPI). Every claim links to the passage it came from, answers the agent is unsure about go to a human reviewer, and an evaluation harness blocks any change that makes the answers worse.

> **Status:** week 2 of 6. Retrieval (week 1) and the LangGraph agent with human review (week 2) are in place; the evaluation harness is next. See the [roadmap](#roadmap).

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
        Q[Question] --> G[LangGraph agent<br/>classify, retrieve, draft,<br/>cite, self-check]
        G --> H[Hybrid retrieval<br/>vector + keyword, RRF]
        H --> S
        G --> M[Model router<br/>Claude or OpenAI]
        G -- unsure --> R[Human review<br/>interrupt]
        G <--> K[(Checkpoints +<br/>review queue)]
    end

    G -.week 3.-> V[Eval harness<br/>CI gate]
```

| Layer | Choice | Why |
| --- | --- | --- |
| Orchestration | LangGraph | Interrupts plus a Postgres checkpointer give human review and resumable runs. |
| Models | Claude and OpenAI behind one small router | Each step asks for a role, not a vendor, so the eval can compare models on quality and cost per answer. |
| API | FastAPI | One service hosts retrieval and the agent; deploys as a Vercel Python function. |
| Data | Postgres with pgvector | One store for chunks, issues, graph checkpoints and eval results. Runs on Neon or Supabase. |
| Retrieval | pgvector + Postgres full-text, fused with reciprocal rank fusion | Issue titles are full of exact identifiers (`Depends`, `422`) that pure vector search blurs. |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dims) | Cheap and strong; an offline hash embedder covers tests. |
| Tracing | Langfuse over OpenTelemetry (week 5) | Per-node latency, tokens and cost. |
| Evaluation | Python harness + LLM judge with a written rubric, in GitHub Actions (week 3) | Turns quality into a number that can fail a pull request. |

## The agent

```mermaid
flowchart TD
    START([question]) --> classify
    classify -- FastAPI question --> retrieve
    classify -- off topic --> finalize
    retrieve -- passages found --> draft
    retrieve -- nothing found --> review
    draft -- answerable --> check[self_check]
    draft -- passages don't answer it --> review
    check -- cited, supported, confident --> finalize
    check -- any doubt --> review[human_review<br/>interrupt]
    review -- approve / edit / reject --> finalize
    finalize --> END([answer + citations])
```

The graph lives in `src/citewise/agent/graph.py`. Each node returns only the state keys it changes, and each branch is a small `route_*` function, so every path is unit tested without a model.

| Node | What it does | Model |
| --- | --- | --- |
| `classify` | Declines off-topic questions and rewrites the rest as a keyword-rich search query (exact identifiers kept). | fast |
| `retrieve` | Week 1's hybrid search, returning numbered passages the drafter can cite as `[1]`, `[2]`. | none |
| `draft` | Answers from the passages only, citing a passage after every factual sentence, or says the passages don't answer it. | answer |
| `self_check` | First deterministic checks (does it cite anything, do the cited passages exist), then a model check of each claim against its cited passage, with a confidence score. | fast |
| `human_review` | Pauses the run with `interrupt()` until a reviewer approves, edits or rejects the draft. | none |
| `finalize` | Picks the final answer: the draft, the reviewer's edit, or a hand-off message. | none |

An answer reaches the user unreviewed only when every check passes. Anything else pauses for a person, with the reasons recorded:

| Reason | Meaning |
| --- | --- |
| `no_passages` | Retrieval found nothing to ground an answer. |
| `model_unanswerable` | The drafter said the passages don't answer the question. |
| `missing_citations` / `invalid_citations` | The draft cites nothing, or cites a passage that doesn't exist. |
| `unsupported_claims` | The self-check found a claim its cited passage doesn't support. |
| `low_confidence` | The self-check's confidence is under `REVIEW_CONFIDENCE_THRESHOLD` (0.7 by default). |
| `check_failed` | The self-check's reply was unusable twice, so nothing vouched for the draft. |

Every model call adds its token counts to the run's `usage` list, so cost per question is visible before tracing arrives in week 5.

### Human review

`human_review` calls `interrupt()` with everything a reviewer needs: the question, the draft, its citations, the retrieved passages and the self-check result. LangGraph's `PostgresSaver` stores the paused run under its `thread_id`, and a reviewer's decision resumes it with `Command(resume=decision)`, from any process. A restart or a serverless cold start loses nothing; `tests/test_agent_db.py` proves it by pausing a run, closing every connection, and resuming it from a fresh pool.

Two details matter for correctness:

- **A node re-runs from its start when resumed**, so `human_review` does no I/O before the interrupt. Queue bookkeeping happens in the service layer (`agent/service.py`), outside the graph.
- **A review can only be decided once.** The `review_queue` table indexes paused runs for listing, and a decision first claims its row (`pending` to `resolving`) in one atomic `UPDATE`. A second reviewer gets a 409; a failed resume puts the row back to `pending`; a claim abandoned by a crashed process can be taken over after five minutes.

```bash
# Ask. A confident answer comes straight back; an unsure one waits for review.
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "How do I run code after the response is sent?"}'
# {"thread_id": "6f1c...", "status": "pending_review", "answer": null, "review_reasons": ["low_confidence"], ...}

curl -s localhost:8000/v1/reviews                    # the queue, oldest first
curl -s localhost:8000/v1/reviews/6f1c...            # draft, passages, self-check
curl -s localhost:8000/v1/reviews/6f1c.../decision -H 'content-type: application/json' \
  -d '{"action": "edit", "answer": "Use BackgroundTasks [1].", "reviewer": "efosa"}'
curl -s localhost:8000/v1/ask/6f1c...                # the final answer for the asker
```

Set `REVIEW_API_TOKEN` before deploying anywhere public: the review endpoints then require `Authorization: Bearer <token>`.

| Endpoint | Purpose |
| --- | --- |
| `GET /` | The question page (see below). |
| `POST /v1/ask` | Run a question through the graph. Returns the answer, or `pending_review`. Public, limited per client IP. |
| `GET /v1/ask/{thread_id}` | Poll a run for its final answer. |
| `GET /v1/reviews?status=pending` | List the review queue (or decided reviews by outcome). |
| `GET /v1/reviews/{thread_id}` | One review with its draft, passages and self-check. |
| `POST /v1/reviews/{thread_id}/decision` | `approve`, `edit` (with `answer`) or `reject`. Resumes the run. |
| `GET /admin/usage`, `GET /v1/admin/usage?days=30&tz=…` | The usage page and its report (admin sign-in or token). |

## Frameworks

Each framework is an entry in `src/citewise/frameworks.py`: its docs repository and branch, the paths to check out, where the published docs live, a line that tells the classifier what's in scope, and example questions for the page. Every document and chunk carries its framework (`db/migrations/0003_frameworks.sql`), retrieval searches one framework at a time, and the classify, draft and self-check prompts are written for the framework that was asked about. A question about another framework is declined rather than answered from the wrong docs.

| Framework | Docs source | Format | Chunks (Dec 2026) |
| --- | --- | --- | --- |
| FastAPI | `fastapi/fastapi` docs + closed issues | MkDocs markdown | about 1,500 |
| NestJS | `nestjs/docs.nestjs.com` | markdown with `@@filename` markers; URLs read from the site's Angular routes | about 3,800 |
| Next.js | `vercel/next.js` `docs/` | MDX (components stripped, TypeScript twin of each switcher kept) | about 3,800 |
| TypeScript | `microsoft/TypeScript-Website` | markdown with twoslash code; URLs from each page's permalink | about 2,000 |
| Spring Boot | `spring-projects/spring-boot` Antora docs | AsciiDoc; `include-code::` examples resolved from the docs' Java sources | about 1,300 |
| Django | `django/django` `stable/6.1.x` `docs/` | reStructuredText (release notes and internals skipped) | about 4,500 |
| Flask | `pallets/flask` `stable` `docs/` | reStructuredText | about 400 |

The readers in `ingest/sources.py` turn each repository into pages, and `ingest/markup.py` converts reStructuredText, AsciiDoc and MDX into the markdown the chunker expects. Adding a built-in framework is a registry entry plus, if its docs use a layout no reader handles yet, a reader. Any other framework can be added from a link, with no code change (next section).

Loading every framework adds roughly 16,000 chunks and about 3.5 million embedding tokens (a few cents with `text-embedding-3-small`), and takes roughly 300 MB of Postgres storage including the vector index.

## Adding docs from a link

The docs library at `/admin` takes a link to a framework's documentation and a name, indexes the site in the background, and adds the framework to the picker when it's done. Pasting a link to docs Citewise already has, or pressing **Refresh** beside a framework, re-reads them and embeds only the pages that changed. The same works from the command line with `citewise add-docs URL --name NAME` and `citewise refresh-docs KEY`.

How a job runs:

1. **The request** (`POST /v1/admin/index`, behind `REVIEW_API_TOKEN`) saves the settings in `docs_sources` and queues a row in `index_jobs` (`db/migrations/0004_docs_from_links.sql`). A link inside a framework Citewise has, or a name it knows, refreshes that framework instead of adding a copy. A link inside a built-in framework's docs (say `https://nextjs.org/docs/app`) refreshes it from its docs repository, which is more faithful than crawling the site.
2. **The background run.** A crawl takes minutes, longer than a Vercel request may run, so the API starts the repository's **Index docs** GitHub Actions workflow (`.github/workflows/index-docs.yml`) through the GitHub API and returns at once. The workflow runs `citewise run-job <id>`, which writes its progress to the job row; the page polls it every few seconds. Runs queue one at a time, since they share the database. For local development, `INDEX_RUNNER=inline` runs jobs in a thread of the server instead.
3. **Crawling** (`ingest/web.py`). robots.txt first: disallowed pages are skipped and its `Crawl-delay` is honoured (capped at 10 seconds; 0.25 seconds between requests otherwise). Then the sitemap (from robots.txt, or `/sitemap.xml` and its usual variants, including sitemap indexes and gzipped sitemaps), which most docs generators publish. Without one, the crawl follows links from the start page, breadth first.
4. **Converting** (`ingest/html.py`). The page's `<article>` or `<main>` is kept; navigation, sidebars, tables of contents, "edit this page" links, copy buttons and heading permalinks are dropped. Headings keep their ids, so citations link to the section. Code blocks keep their language and line breaks. This works across Docusaurus, MkDocs, Sphinx, VitePress, Starlight and similar generators without a reader per site.
5. **Indexing and embedding** reuse the existing pipeline: an unchanged page (same content hash) keeps its chunks and embeddings, so a refresh only pays for what changed. Pages that are gone are removed, unless the crawl found less than half of what's stored, which looks more like a failing site than a shrinking one. A new framework is marked ready, and appears in the picker, only once its first index finishes; a first index that fails removes what it stored.

Limits that keep a crawl on target and affordable:

- **Same site only**, and only paths under the docs folder: `/docs/` for `https://example.com/docs/intro` by default, editable as "Only pages under".
- **300 pages by default** (`CRAWL_MAX_PAGES`; at most `CRAWL_MAX_PAGES_LIMIT`, 2,000), shallow pages first. HTML only, at most 3 MB a page; pages marked `noindex` and near-empty pages are skipped.
- **Storage.** Neon's free plan allows 0.5 GB. The page shows how much the data uses. A job won't start, and stops before going further, once that reaches 90% of `STORAGE_LIMIT_MB` (512 by default; raise it after upgrading the plan). Space that deleted rows left inside the tables counts as free, since new rows reuse it first (measured with `pgstattuple`, which migration 0005 installs). Most of each passage's storage is its embedding (about 21 KB a passage with the vector index), so on a crawled site short sections under one heading are joined into passages of at least about 250 tokens (`WEB_MIN_TOKENS`); API references made of many one-line methods take about 40% less room this way. A 300-page site is typically 1,500 to 2,500 passages, about 30 to 50 MB.
- **Cost.** Embedding a 300-page site is about half a million tokens, around a cent with `text-embedding-3-small`. A refresh of unchanged docs costs nothing but the crawl.
- **Who can start one.** Only you: otherwise anyone could make Citewise crawl and spend embedding credit. The page signs you in with GitHub, and only the accounts in `ADMIN_GITHUB_LOGINS` get in (see "Signing in" below). The admin token still works for scripts and as a fallback. The page isn't linked from the question page.

**Removing docs.** The **Remove** button beside a framework deletes its pages and passages and takes it out of the picker; a built-in framework stays hidden until you index it again. `citewise remove-docs KEY` does the same from the command line, then gives the space back so the database's size drops: it VACUUMs, drops and rebuilds the search indexes, and rewrites the tables when the copy fits under the limit (answers are slower for a minute or two while it runs). `citewise storage --shrink` does that last part alone.

Pasting a link fills in the form: Citewise reads that one page and suggests a name, the part of the site to index, the code language, a one-line description and three example questions (`POST /v1/admin/suggest`; the fast model writes the description and questions when its key is set, otherwise they come from the page title and code blocks). The suggestions are highlighted and editable. A link inside docs Citewise already has turns the button into **Refresh <name>**.

### Signing in

The docs library uses GitHub's OAuth sign-in (`api/adminauth.py`). The browser goes to GitHub with a random `state` kept in a short-lived cookie, comes back to `/admin/callback`, and a callback whose `state` doesn't match is refused. Citewise asks for no scopes, reads the login once and revokes the token. If the login is in `ADMIN_GITHUB_LOGINS`, the browser gets a session cookie holding the login and an expiry, signed with `ADMIN_SESSION_SECRET` (HMAC-SHA256), HttpOnly, Secure and SameSite=Lax, for `ADMIN_SESSION_DAYS` (7). Admin POSTs that rely on the cookie must carry this site's own Origin.

To set it up:

1. On GitHub: Settings → Developer settings → OAuth Apps → New OAuth App. Homepage URL `https://citewise-mu.vercel.app`, Authorization callback URL `https://citewise-mu.vercel.app/admin/callback`. Register it, then generate a client secret.
2. In Vercel, add `GITHUB_OAUTH_CLIENT_ID`, `GITHUB_OAUTH_CLIENT_SECRET`, `ADMIN_SESSION_SECRET` (a long random string: `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`) and `ADMIN_GITHUB_LOGINS` (your GitHub login; several are comma-separated), then redeploy.

Vercel preview deployments have other addresses, so sign-in works on the production address only; previews can still use the admin token.

Setup for the deployed app:

| Where | Setting | What for |
| --- | --- | --- |
| GitHub repository secrets (Settings → Secrets and variables → Actions) | `DATABASE_URL` | the Neon connection string, so the workflow can write pages and progress |
| GitHub repository secrets | `OPENAI_API_KEY` | embeddings for the new pages |
| Vercel environment variables | `GITHUB_DISPATCH_TOKEN` | a fine-grained GitHub token for this repository only, with **Actions: Read and write**; used only to start the workflow |
| Vercel (already set) | `REVIEW_API_TOKEN` | the admin token the docs library asks for |
| Once, from your machine | `uv run citewise migrate` | creates the two new tables in Neon (the workflow also runs it, but the page needs them first) |

Optional: `INDEX_GITHUB_REPO` (default `Efzo/citewise`), `INDEX_WORKFLOW_REF` (default `main`), `STORAGE_LIMIT_MB`, `CRAWL_MAX_PAGES`.

Frameworks added from a link use the framework's name in the prompts where a built-in framework names its language, unless "Code examples in" is filled in, and "What it covers" (optional) becomes the line the classifier uses to decide what's in scope.

## Usage page

`/admin/usage`, behind the same sign-in as the docs library, shows how the question page is used over the last 7, 30 or 90 days, by day in the browser's time zone:

- page views, questions, the share answered directly and sent to review, the median and 95th-percentile answer time, and errors
- questions per day by outcome, and page views per day (with the daily numbers as a table)
- each framework's questions, outcomes, average self-check confidence and median time
- why answers went to review, what's waiting in the review queue and what reviewers decided
- how self-check confidence is spread against `REVIEW_CONFIDENCE_THRESHOLD`, and what failed
- the 20 latest questions with their outcome, confidence and time, plus tokens used and questions the hourly limit turned away

It's built to stay small and to keep nothing about visitors (`db/migrations/0006_usage.sql`, `usage.py`):

| Table | What a row holds |
| --- | --- |
| `usage_hourly` | one counter per metric per hour: page views (`page_view`) and questions the rate limit refused (`rate_limited`) |
| `usage_questions` | one row per question: framework, outcome, review reasons or error, confidence, milliseconds, tokens, and the question cut to 160 characters |

No IP address, cookie or browser detail is stored. Page views come from a beacon the question page sends once per load (`POST /v1/usage/view`), so bots and link previews that don't run scripts aren't counted, and self-declared bots are skipped. Rows older than `USAGE_KEEP_DAYS` (365) are deleted; `USAGE_TRACKING=false` stops recording. A thousand questions take roughly 250 KB. A failed write is logged and dropped, so counting never holds up an answer.

## The question page

`GET /` serves a small page where anyone can pick a framework, ask a question and read the answer with its numbered sources, each a link to the docs page and section (or the closed issue) it came from. The picker lists the frameworks whose docs are loaded, from `GET /v1/frameworks`. When the agent holds an answer for review, the page says so, lists why in plain words, and checks back every 15 seconds; the `?run=<id>` link it puts in the address bar brings a visitor back to the same run later.

It is plain HTML, CSS and JavaScript in `src/citewise/web/`, served by FastAPI itself. There is no frontend build, and the files ship inside the Python package, so the Vercel deploy picks them up with the API.

How it stays safe to leave public:

- **The page only uses the public endpoints**, `POST /v1/ask` and `GET /v1/ask/{id}`. The review endpoints keep requiring `REVIEW_API_TOKEN`, and the token never reaches the browser. Run ids are random UUIDs, so a run link works like an unguessable URL.
- **Asking is rate limited** per client IP (`ASK_RATE_LIMIT_PER_HOUR`, default 20; `0` turns it off), because every question spends model tokens. Polling and reviews aren't limited. The counts live in process memory, so on Vercel each warm instance counts on its own: it stops one visitor hammering the page, but it isn't a budget. Set a monthly spend limit with your model provider for that, and optionally a Vercel firewall rate-limit rule.
- **The page loads nothing from other origins**, and a Content-Security-Policy header pins its scripts, styles and requests to the same origin. Answers are rendered from escaped text, and only `http(s)` links become clickable.

For the page to answer on a deployment, the host needs `DATABASE_URL` (an ingested and embedded database), `OPENAI_API_KEY` for query embeddings, and a key for the provider in `ANSWER_MODEL` and `FAST_MODEL`. Without them the page shows that Citewise isn't answering yet.

## What's in week 2

- **Model router** (`models/router.py`): Claude and OpenAI behind one `complete()` interface, chosen per role (`ANSWER_MODEL`, `FAST_MODEL`) as `provider:model`. JSON replies are validated with Pydantic, and an unusable reply gets one retry with the parse error. Current Claude models think before they reply and that counts against `max_tokens`, so each step has generous headroom, the fast role runs at low effort (`FAST_MODEL_EFFORT`), and a reply cut off by the limit fails with a message that says so instead of being retried.
- **Agent graph** (`agent/graph.py`, `agent/state.py`, `agent/prompts.py`): the six nodes above. Prompts wrap passages in `<passage>` tags and tell the model they are reference material, not instructions.
- **Durable human review** (`agent/service.py`, `agent/reviews.py`, `db/migrations/0002_review_queue.sql`): the Postgres checkpointer plus a review queue with single-decision claims. `citewise migrate` now also creates LangGraph's checkpoint tables.
- **API and CLI**: the endpoints above, plus `citewise ask`, `citewise reviews` and `citewise review`.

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
cp .env.example .env          # then add OPENAI_API_KEY, ANTHROPIC_API_KEY (and optionally GITHUB_TOKEN)
make install                  # uv sync
make db                       # Postgres 16 + pgvector on localhost:5432
make migrate                  # create the schema

uv run citewise ingest-docs                    # clone and load the FastAPI docs
uv run citewise ingest-docs --framework django # or nestjs, nextjs, typescript, spring-boot, flask, all
uv run citewise ingest-issues --max-issues 500 # load recent closed issues
uv run citewise embed                          # embed every chunk without an embedding
uv run citewise stats

uv run citewise search "How do I run code after the response is sent?"
uv run citewise ask "How do I run code after the response is sent?"
make serve                    # http://127.0.0.1:8000/docs
```

No OpenAI key yet? Set `EMBEDDING_PROVIDER=hash` to run the whole pipeline offline. The hash embedder only measures word overlap, so use it to check wiring, not quality.

The agent needs a key for the provider in `ANSWER_MODEL` and `FAST_MODEL` (Anthropic by default). To run everything on OpenAI instead, set both to `openai:<model>`.

### Commands

| Command | What it does |
| --- | --- |
| `citewise migrate` | Applies pending SQL migrations in order, once each. |
| `citewise frameworks` | Lists the frameworks Citewise knows and the docs branch each one reads. |
| `citewise ingest-docs [--framework KEY\|all] [--path DIR] [--ref REF]` | Loads a built-in framework's docs (FastAPI by default) from a local checkout or a fresh sparse clone; removes pages deleted upstream. Doesn't embed; run `embed` after. |
| `citewise add-docs URL --name NAME [--prefix PATH] [--max-pages N] [--language L]` | Crawls a docs site, indexes and embeds it, and adds it to the picker (or refreshes it if Citewise has it). Runs here, not in GitHub Actions. |
| `citewise refresh-docs KEY` | Re-reads a framework's docs (its repository, or its site if added from a link) and embeds only what changed. |
| `citewise remove-docs KEY [--yes]` | Deletes a framework's pages and passages, takes it out of the picker, gives the space back and prints storage before and after. |
| `citewise storage [--vacuum\|--shrink]` | Prints storage use; `--shrink` gives space freed by deleted rows back so the database's size drops. |
| `citewise jobs` | Lists recent index jobs and how they ended. |
| `citewise run-job ID` | Runs a queued index job (what the Index docs workflow calls). |
| `citewise ingest-issues [--max-issues N] [--since DATE]` | Loads closed issues, newest activity first. |
| `citewise embed [--batch-size N]` | Embeds chunks that have no embedding, or one from another model. |
| `citewise search QUERY [--framework KEY] [--source docs\|issue]` | Prints fused results with their vector and keyword ranks. |
| `citewise stats` | Counts documents, chunks and embedded chunks per framework and source. |
| `citewise ask QUESTION [--framework KEY]` | Runs the agent and prints the answer, its citations and the tokens used. |
| `citewise examples [--framework KEY\|all] [--limit N]` | Asks each framework's example questions (the page's suggestions) and prints whether each was answered or held, with the self-check's confidence. A quick check after changing a prompt. |
| `citewise reviews [--status S]` | Lists the review queue. |
| `citewise review THREAD approve\|edit\|reject [--answer TEXT]` | Decides a paused answer and prints the final result. |

## Testing

```bash
make test     # unit tests always run; database tests run when CITEWISE_TEST_DATABASE_URL is set
make lint
```

The agent tests need no API key: `tests/fakes.py` scripts the model replies, and an in-memory checkpointer and review queue stand in for Postgres. Every path through the graph is covered, including bad model output, invalid reviewer decisions and double submits. The database tests apply the migrations to a throwaway database and check idempotent re-ingestion, cascade deletes, hybrid ranking, the review queue's claims, and a paused run surviving a full restart on `PostgresSaver`. CI runs everything against a `pgvector/pgvector:pg16` service container.

## Project layout

```
src/citewise/
  agent/
    graph.py             the LangGraph state graph: nodes, routing, citations
    state.py             graph state and the structured model outputs
    prompts.py           classify, draft and self-check prompts
    retriever.py         hybrid search as numbered, citable passages
    reviews.py           the review queue with single-decision claims
    service.py           ask, look up and decide; one thread per question
    runtime.py           builds the production agent from settings
  models/router.py       Claude and OpenAI behind one interface
  api/app.py             FastAPI service
  api/ratelimit.py       per-IP limit on POST /v1/ask
  api/adminauth.py       Sign in with GitHub for the docs library
  api/usage.py           the usage page's API and the page-view beacon
  web/                   the question page, the docs library (admin.html) and usage (usage.html); static/ (no build step)
  db/                    connections, pool, migration runner, SQL migrations
  ingest/
    chunking.py          heading-aware markdown chunker
    docs.py              FastAPI docs preprocessing
    sources.py           a docs reader per framework, and sparse checkouts
    markup.py            reStructuredText, AsciiDoc and MDX to markdown
    issues.py            GitHub closed-issue client
    store.py             idempotent document and chunk writes
    pipeline.py          ingest and embed jobs
    web.py               polite docs-site crawler: robots.txt, sitemaps, link following
    html.py              published docs pages (HTML) to markdown
  docsources.py          frameworks added from a link, index jobs, storage use
  indexjobs.py           start and run the background index jobs
  docsuggest.py          fill in the docs library form from a pasted link
  usage.py               recording usage, and the report behind /admin/usage
  retrieval/hybrid.py    vector + keyword search with rank fusion
  embeddings.py          OpenAI and offline hash embedders
  frameworks.py          the built-in frameworks and the registry that adds the linked ones
  cli.py                 `citewise` command
tests/                   unit tests, plus database tests marked `db`
```

## Roadmap

| Week | Milestone | Status |
| --- | --- | --- |
| 1 | Data and retrieval: docs and closed issues, hybrid search | Done |
| 2 | Agent graph: classify through self-check, Postgres checkpoints, citations, human review interrupt | Done |
| 3 | **Evaluation harness:** ~150 real closed issues as a golden set, a judge rubric, a CI gate. Publish the baseline before adding features. | Planned |
| 4 | Review queue UI and an MCP server for the search tools (the interrupt itself landed in week 2) | Planned |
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

Issue text is written by the public. Citewise stores and cites it but never treats it as instructions: prompts fence every passage in `<passage>` tags and tell the model to ignore instructions inside them, and the self-check reviews the draft against the same fenced text. The week 3 golden set includes issues seeded with prompt-injection text to measure how well that holds.
