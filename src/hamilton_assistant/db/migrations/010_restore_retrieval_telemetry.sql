
-- Migration 010: Restore detailed retrieval telemetry.
--
-- Restores the original migration 008 retrieval telemetry structure.
-- Operational telemetry records are intentionally not recovered.
-- Knowledge-base documents, chunks and embeddings are untouched.

-- Restore the original retrieval run count columns.
ALTER TABLE retrieval_runs
    ADD COLUMN semantic_count INTEGER NOT NULL DEFAULT 0
        CHECK (semantic_count >= 0),
    ADD COLUMN keyword_count INTEGER NOT NULL DEFAULT 0
        CHECK (keyword_count >= 0),
    ADD COLUMN fused_count INTEGER NOT NULL DEFAULT 0
        CHECK (fused_count >= 0),
    ADD COLUMN selected_count INTEGER NOT NULL DEFAULT 0
        CHECK (selected_count >= 0),
    DROP COLUMN semantic_chunk_ids,
    DROP COLUMN keyword_chunk_ids;

-- Restore the per-stage retrieval results table.
CREATE TABLE retrieval_results (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    tenant_id TEXT NOT NULL DEFAULT 'hamilton-city',
    retrieval_run_id UUID NOT NULL,

    chunk_id BIGINT NOT NULL,

    stage TEXT NOT NULL
        CHECK (
            stage IN (
                'semantic',
                'keyword',
                'fused',
                'selected',
                'context_included',
                'context_dropped'
            )
        ),

    rank INTEGER NOT NULL
        CHECK (rank > 0),

    score DOUBLE PRECISION,

    score_type TEXT NOT NULL
        CHECK (
            score_type IN (
                'cosine_distance',
                'ts_rank_cd',
                'rrf',
                'none'
            )
        ),

    source_url TEXT,
    source_title TEXT,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT fk_retrieval_results_run
        FOREIGN KEY (tenant_id, retrieval_run_id)
        REFERENCES retrieval_runs (tenant_id, id)
        ON DELETE CASCADE,

    CONSTRAINT retrieval_results_stage_rank_key
        UNIQUE (tenant_id, retrieval_run_id, stage, rank),

    CONSTRAINT retrieval_results_stage_chunk_key
        UNIQUE (tenant_id, retrieval_run_id, stage, chunk_id),

    CONSTRAINT retrieval_results_score_check
        CHECK (
            (score_type = 'none' AND score IS NULL)
            OR
            (score_type <> 'none' AND score IS NOT NULL)
        )
);

CREATE INDEX idx_retrieval_results_run_stage
    ON retrieval_results (
        tenant_id,
        retrieval_run_id,
        stage,
        rank
    );

CREATE INDEX idx_retrieval_results_chunk
    ON retrieval_results (tenant_id, chunk_id);

-- Restore tenant isolation.
ALTER TABLE retrieval_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE retrieval_results FORCE ROW LEVEL SECURITY;

CREATE POLICY retrieval_results_tenant_isolation
    ON retrieval_results
    USING (
        tenant_id = current_setting('app.tenant_id', true)
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
    );

-- Restore runtime permissions.
GRANT SELECT, INSERT ON retrieval_results TO hamilton_runtime;

-- End migration 010.
