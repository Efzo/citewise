-- Usage of the question page, for the admin usage page (/admin/usage).
--
-- Kept small on purpose: no IP addresses, cookies or other visitor details.
--
-- usage_hourly holds counters by the hour: page views of the question page
-- ('page_view') and questions turned away by the rate limit ('rate_limited').
-- One row per metric per hour, however busy the site is.
--
-- usage_questions holds one compact row per question asked: its framework, how
-- it ended, why it went to review, the self-check's confidence, how long it took
-- and the tokens it spent. The question itself is kept cut to 160 characters, so
-- the page can show what people ask. Rows older than USAGE_KEEP_DAYS are deleted.

CREATE TABLE usage_hourly (
    hour    timestamptz NOT NULL,
    metric  text        NOT NULL,
    count   integer     NOT NULL DEFAULT 0,
    PRIMARY KEY (hour, metric)
);

CREATE TABLE usage_questions (
    id             bigserial   PRIMARY KEY,
    asked_at       timestamptz NOT NULL DEFAULT now(),
    framework      text        NOT NULL,
    -- answered, pending_review (sent to a reviewer), declined (off topic) or error
    outcome        text        NOT NULL,
    -- the review reasons, or for an error what failed
    reasons        text[]      NOT NULL DEFAULT '{}',
    confidence     real,
    duration_ms    integer     NOT NULL,
    input_tokens   integer     NOT NULL DEFAULT 0,
    output_tokens  integer     NOT NULL DEFAULT 0,
    question       text        NOT NULL DEFAULT ''
);

CREATE INDEX usage_questions_asked_at_idx ON usage_questions (asked_at);
