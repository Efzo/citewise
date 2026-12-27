-- Frameworks added from a docs link, and the background jobs that index them.
--
-- A framework added on the admin page (or with `citewise add-docs`) is a row in
-- docs_sources; its pages and chunks go in documents and chunks like any other
-- framework's, keyed by docs_sources.key. Built-in frameworks stay in
-- citewise/frameworks.py and only appear here through their index_jobs.

CREATE TABLE docs_sources (
    key          text        PRIMARY KEY,
    name         text        NOT NULL,
    language     text        NOT NULL DEFAULT '',
    -- one line the classifier uses to decide what's in scope
    scope        text        NOT NULL DEFAULT '',
    start_url    text        NOT NULL,
    -- only pages whose path starts with this are indexed, e.g. /docs/
    path_prefix  text        NOT NULL DEFAULT '/',
    max_pages    integer     NOT NULL DEFAULT 300 CHECK (max_pages > 0),
    examples     text[]      NOT NULL DEFAULT '{}',
    -- set once the first index finishes; the picker only lists ready frameworks
    ready_at     timestamptz,
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE index_jobs (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    framework       text        NOT NULL,
    -- add: first index of a framework from a link; refresh: re-read an existing one
    kind            text        NOT NULL CHECK (kind IN ('add', 'refresh')),
    status          text        NOT NULL DEFAULT 'queued'
                    CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    -- what the job is doing now: waiting, crawling, indexing, embedding, done
    stage           text        NOT NULL DEFAULT 'waiting',
    pages_found     integer     NOT NULL DEFAULT 0,
    pages_done      integer     NOT NULL DEFAULT 0,
    pages_changed   integer     NOT NULL DEFAULT 0,
    pages_removed   integer     NOT NULL DEFAULT 0,
    chunks_to_embed integer     NOT NULL DEFAULT 0,
    chunks_embedded integer     NOT NULL DEFAULT 0,
    message         text        NOT NULL DEFAULT '',
    -- the GitHub Actions run that did the work, when it ran there
    run_url         text,
    created_at      timestamptz NOT NULL DEFAULT now(),
    started_at      timestamptz,
    finished_at     timestamptz,
    -- a heartbeat: the runner touches it as it works, so a dead job can be spotted
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX index_jobs_recent_idx ON index_jobs (created_at DESC);
-- One open job per framework: two crawls of the same docs would fight over its rows.
CREATE UNIQUE INDEX index_jobs_one_open_idx ON index_jobs (framework)
    WHERE status IN ('queued', 'running');
