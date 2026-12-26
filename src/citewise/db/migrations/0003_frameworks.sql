-- Answer questions about more than one framework.
--
-- Every document and chunk now belongs to a framework (fastapi, nestjs, django
-- and so on; see citewise/frameworks.py). Existing rows are all FastAPI.
-- chunks carries its own copy so retrieval can filter on it without a join
-- inside the vector search.

ALTER TABLE documents ADD COLUMN framework text NOT NULL DEFAULT 'fastapi';
ALTER TABLE documents DROP CONSTRAINT documents_source_external_id_key;
ALTER TABLE documents ADD CONSTRAINT documents_framework_source_external_id_key
    UNIQUE (framework, source, external_id);
CREATE INDEX documents_framework_idx ON documents (framework);

ALTER TABLE chunks ADD COLUMN framework text NOT NULL DEFAULT 'fastapi';
CREATE INDEX chunks_framework_idx ON chunks (framework);

-- Reviewers see which framework a held answer is about.
ALTER TABLE review_queue ADD COLUMN framework text NOT NULL DEFAULT 'fastapi';
