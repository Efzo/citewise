-- The human review queue.
--
-- LangGraph's checkpointer (its own tables, created by `citewise migrate`) holds
-- the paused run itself. This table is the index over those runs that reviewers
-- browse: one row per run that stopped at the review interrupt, with the reasons
-- and the draft copied out so listing the queue never has to load a checkpoint.

CREATE TABLE review_queue (
    -- the LangGraph thread_id of the paused run
    thread_id   text        PRIMARY KEY,
    question    text        NOT NULL,
    reasons     text[]      NOT NULL DEFAULT '{}',
    -- the interrupt payload: draft, citations, passages and self-check result
    request     jsonb       NOT NULL,
    -- resolving: a reviewer's decision is being applied (guards double submits)
    status      text        NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'resolving', 'approved', 'edited', 'rejected')),
    decision    jsonb,
    created_at  timestamptz NOT NULL DEFAULT now(),
    claimed_at  timestamptz,
    decided_at  timestamptz
);

CREATE INDEX review_queue_open_idx ON review_queue (created_at)
    WHERE status IN ('pending', 'resolving');
