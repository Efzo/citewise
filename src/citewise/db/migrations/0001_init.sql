-- Citewise core schema: source documents, closed GitHub issues, and searchable chunks.
--
-- Everything the agent cites lives in two tables:
--   documents  one row per source page (a docs page or a closed issue)
--   chunks     the passages retrieval ranks and the agent cites
-- Later migrations add LangGraph checkpoints, the review queue and eval results
-- to the same database.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source        text        NOT NULL CHECK (source IN ('docs', 'issue')),
    -- docs: path under docs/<lang>/docs, e.g. tutorial/first-steps.md
    -- issue: the issue number as text
    external_id   text        NOT NULL,
    title         text        NOT NULL,
    url           text        NOT NULL,
    -- sha256 over the chunk texts; re-ingesting an unchanged page is a no-op
    content_hash  text        NOT NULL,
    metadata      jsonb       NOT NULL DEFAULT '{}'::jsonb,
    ingested_at   timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (source, external_id)
);

CREATE INDEX documents_source_idx ON documents (source);

-- Structured fields for closed issues. The golden eval set (week 3) is drawn
-- from issues with an accepted answer, so that answer gets its own column.
CREATE TABLE issues (
    document_id          bigint      PRIMARY KEY REFERENCES documents (id) ON DELETE CASCADE,
    number               integer     NOT NULL UNIQUE,
    state_reason         text,
    labels               text[]      NOT NULL DEFAULT '{}',
    author               text,
    comments_count       integer     NOT NULL DEFAULT 0,
    created_at           timestamptz NOT NULL,
    closed_at            timestamptz,
    accepted_comment_id  bigint
);

CREATE INDEX issues_closed_at_idx ON issues (closed_at DESC);

CREATE TABLE chunks (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id     bigint      NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index     integer     NOT NULL,
    heading_path    text[]      NOT NULL DEFAULT '{}',
    -- heading_path joined with " > ", kept as text so the generated column stays immutable
    heading         text        NOT NULL DEFAULT '',
    -- fragment for the citation link: a docs heading id or issuecomment-<id>
    anchor          text,
    content         text        NOT NULL,
    token_estimate  integer     NOT NULL,
    -- filled by `citewise embed`; NULL means the chunk still needs an embedding
    embedding       vector(1536),
    embedding_model text,
    -- headings (including issue titles) weigh more than body text in keyword search
    search_tsv      tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', heading), 'A')
        || setweight(to_tsvector('english', content), 'B')
    ) STORED,
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);

-- Approximate nearest neighbour search on cosine distance.
CREATE INDEX chunks_embedding_hnsw_idx ON chunks USING hnsw (embedding vector_cosine_ops);
-- Keyword search.
CREATE INDEX chunks_search_tsv_idx ON chunks USING gin (search_tsv);
-- Finds chunks that still need embedding.
CREATE INDEX chunks_pending_embedding_idx ON chunks (id) WHERE embedding IS NULL;
