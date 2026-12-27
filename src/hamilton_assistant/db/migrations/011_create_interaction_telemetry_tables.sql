-- Migration 011: Additive interaction and retrieval telemetry.
--
-- Adds three telemetry tables without changing existing application,
-- retrieval, or knowledge-base tables. Chunk IDs intentionally have no FK
-- so telemetry remains valid across knowledge-base re-ingestion.

-- ============================================================
-- 1. One aggregate metrics snapshot per interaction
-- ============================================================

CREATE TABLE interaction_metrics (
    tenant_id TEXT NOT NULL,
    interaction_id UUID NOT NULL,

    answer_total_tokens BIGINT
        CHECK (answer_total_tokens IS NULL OR answer_total_tokens >= 0),
    answer_cost_usd NUMERIC
        CHECK (answer_cost_usd IS NULL OR answer_cost_usd >= 0),
    answer_latency_ms BIGINT
        CHECK (answer_latency_ms IS NULL OR answer_latency_ms >= 0),

    preprocessing_total_tokens BIGINT
        CHECK (preprocessing_total_tokens IS NULL OR preprocessing_total_tokens >= 0),
    preprocessing_cost_usd NUMERIC
        CHECK (preprocessing_cost_usd IS NULL OR preprocessing_cost_usd >= 0),
    preprocessing_latency_ms BIGINT
        CHECK (preprocessing_latency_ms IS NULL OR preprocessing_latency_ms >= 0),

    voyage_total_tokens BIGINT
        CHECK (voyage_total_tokens IS NULL OR voyage_total_tokens >= 0),
    voyage_cost_usd NUMERIC
        CHECK (voyage_cost_usd IS NULL OR voyage_cost_usd >= 0),
    voyage_latency_ms BIGINT
        CHECK (voyage_latency_ms IS NULL OR voyage_latency_ms >= 0),

    total_tokens BIGINT NOT NULL DEFAULT 0
        CHECK (total_tokens >= 0),
    total_cost_usd NUMERIC NOT NULL DEFAULT 0
        CHECK (total_cost_usd >= 0),
    total_latency_ms BIGINT NOT NULL DEFAULT 0
        CHECK (total_latency_ms >= 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT interaction_metrics_pkey
        PRIMARY KEY (tenant_id, interaction_id),

    CONSTRAINT fk_interaction_metrics_interaction
        FOREIGN KEY (tenant_id, interaction_id)
        REFERENCES interactions (tenant_id, id)
        ON DELETE CASCADE
);

CREATE INDEX idx_interaction_metrics_created
    ON interaction_metrics (tenant_id, created_at DESC);

-- ============================================================
-- 2. Ordered semantic and keyword results for each retrieval query
-- ============================================================

CREATE TABLE query_retrieval_results (
    tenant_id TEXT NOT NULL,
    retrieval_run_id UUID NOT NULL,
    query_index INTEGER NOT NULL
        CHECK (query_index >= 0),
    query_type TEXT NOT NULL
        CHECK (query_type IN ('primary', 'alternative')),

    semantic_chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::BIGINT[],
    keyword_chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::BIGINT[],

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT query_retrieval_results_pkey
        PRIMARY KEY (tenant_id, retrieval_run_id, query_index),

    CONSTRAINT fk_query_retrieval_results_run
        FOREIGN KEY (tenant_id, retrieval_run_id)
        REFERENCES retrieval_runs (tenant_id, id)
        ON DELETE CASCADE
);

CREATE INDEX idx_query_retrieval_results_created
    ON query_retrieval_results (tenant_id, created_at DESC);

-- ============================================================
-- 3. Ordered chunk IDs at each aggregate retrieval stage
-- ============================================================

CREATE TABLE retrieval_run_results (
    tenant_id TEXT NOT NULL,
    retrieval_run_id UUID NOT NULL,

    fused_chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::BIGINT[],
    reranked_chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::BIGINT[],
    selected_chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::BIGINT[],
    context_chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::BIGINT[],
    dropped_chunk_ids BIGINT[] NOT NULL DEFAULT '{}'::BIGINT[],

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT retrieval_run_results_pkey
        PRIMARY KEY (tenant_id, retrieval_run_id),

    CONSTRAINT fk_retrieval_run_results_run
        FOREIGN KEY (tenant_id, retrieval_run_id)
        REFERENCES retrieval_runs (tenant_id, id)
        ON DELETE CASCADE
);

CREATE INDEX idx_retrieval_run_results_created
    ON retrieval_run_results (tenant_id, created_at DESC);

-- ============================================================
-- 4. Enforce tenant isolation on all new telemetry tables
-- ============================================================

ALTER TABLE interaction_metrics ENABLE ROW LEVEL SECURITY;
ALTER TABLE interaction_metrics FORCE ROW LEVEL SECURITY;

CREATE POLICY interaction_metrics_tenant_isolation
    ON interaction_metrics
    FOR ALL
    USING (
        tenant_id = current_setting('app.tenant_id', true)
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
    );

ALTER TABLE query_retrieval_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE query_retrieval_results FORCE ROW LEVEL SECURITY;

CREATE POLICY query_retrieval_results_tenant_isolation
    ON query_retrieval_results
    FOR ALL
    USING (
        tenant_id = current_setting('app.tenant_id', true)
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
    );

ALTER TABLE retrieval_run_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE retrieval_run_results FORCE ROW LEVEL SECURITY;

CREATE POLICY retrieval_run_results_tenant_isolation
    ON retrieval_run_results
    FOR ALL
    USING (
        tenant_id = current_setting('app.tenant_id', true)
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
    );

-- ============================================================
-- 5. Runtime permissions
-- ============================================================

GRANT SELECT, INSERT ON interaction_metrics TO hamilton_runtime;
GRANT SELECT, INSERT ON query_retrieval_results TO hamilton_runtime;
GRANT SELECT, INSERT ON retrieval_run_results TO hamilton_runtime;

-- No UPDATE or DELETE permission is granted. Metrics are write-once snapshots.
-- The ingestion role receives no permissions on these telemetry tables.

-- End migration 011.
