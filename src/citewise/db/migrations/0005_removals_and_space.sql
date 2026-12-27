-- Removing a framework, and measuring free space inside the database.
--
-- removed_frameworks hides a built-in framework (listed in citewise/frameworks.py)
-- after its pages were removed from the docs library. Frameworks added from a
-- link are removed by deleting their docs_sources row, so they never appear here.
-- Pasting a removed built-in framework's link again indexes it and takes it off
-- this list.

CREATE TABLE removed_frameworks (
    key         text        PRIMARY KEY,
    removed_at  timestamptz NOT NULL DEFAULT now()
);

-- pgstattuple measures the space inside tables that deleted rows left behind.
-- Postgres keeps that space for reuse rather than shrinking its files, so the
-- storage check counts it as available. Not every host offers the extension;
-- without it the check falls back to the database's size on disk.
DO $$
BEGIN
    CREATE EXTENSION IF NOT EXISTS pgstattuple;
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'pgstattuple is not available: %', SQLERRM;
END
$$;
