-- Simplify retrieval telemetry to one compact record per retrieval run.
-- Existing retrieval telemetry is intentionally cleared.
-- Knowledge-base documents, chunks, and embeddings are not modified.

DROP TABLE IF EXISTS retrieval_results;

TRUNCATE TABLE retrieval_runs;

ALTER TABLE retrieval_runs
    ADD COLUMN semantic_chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::BIGINT[],
    ADD COLUMN keyword_chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::BIGINT[],
    DROP COLUMN semantic_count,
    DROP COLUMN keyword_count,
    DROP COLUMN fused_count,
    DROP COLUMN selected_count;

COMMENT ON COLUMN retrieval_runs.semantic_chunk_ids IS
    'Semantic retrieval chunk IDs in retrieval rank order.';

COMMENT ON COLUMN retrieval_runs.keyword_chunk_ids IS
    'Keyword retrieval chunk IDs in retrieval rank order.';
