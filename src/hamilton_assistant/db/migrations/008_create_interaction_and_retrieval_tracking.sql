-- Migration 008: Interaction and retrieval observability
--
-- Adds:
--   1. Conversation token aggregates
--   2. Per-turn interactions
--   3. Interaction relationships on messages and model usage
--   4. Retrieval run summaries
--   5. Per-stage retrieval result records
--
-- Existing historical records remain valid.
-- No knowledge-base tables are modified.

-- ============================================================
-- 1. Conversation token aggregates
-- ============================================================

ALTER TABLE conversations
    ADD COLUMN total_input_tokens BIGINT NOT NULL DEFAULT 0
        CHECK (total_input_tokens >= 0),
    ADD COLUMN total_output_tokens BIGINT NOT NULL DEFAULT 0
        CHECK (total_output_tokens >= 0),
    ADD COLUMN total_tokens BIGINT
        GENERATED ALWAYS AS (
            total_input_tokens + total_output_tokens
        ) STORED;

-- ============================================================
-- 2. Interactions
-- One interaction = one resident question and assistant turn.
-- ============================================================

CREATE TABLE interactions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    tenant_id TEXT NOT NULL DEFAULT 'hamilton-city',
    conversation_id UUID NOT NULL,

    interaction_number INTEGER NOT NULL
        CHECK (interaction_number > 0),

    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (
            status IN (
                'pending',
                'streaming',
                'completed',
                'failed',
                'interrupted'
            )
        ),

    input_tokens BIGINT NOT NULL DEFAULT 0
        CHECK (input_tokens >= 0),

    output_tokens BIGINT NOT NULL DEFAULT 0
        CHECK (output_tokens >= 0),

    total_tokens BIGINT
        GENERATED ALWAYS AS (
            input_tokens + output_tokens
        ) STORED,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,

    CONSTRAINT interactions_tenant_id_id_key
        UNIQUE (tenant_id, id),

    CONSTRAINT interactions_tenant_conversation_id_key
        UNIQUE (tenant_id, conversation_id, id),

    CONSTRAINT interactions_conversation_number_key
        UNIQUE (tenant_id, conversation_id, interaction_number),

    CONSTRAINT fk_interactions_conversation
        FOREIGN KEY (tenant_id, conversation_id)
        REFERENCES conversations (tenant_id, id)
        ON DELETE CASCADE,

    CONSTRAINT interactions_completion_check
        CHECK (
            (status IN ('pending', 'streaming') AND completed_at IS NULL)
            OR
            (status IN ('completed', 'failed', 'interrupted')
                AND completed_at IS NOT NULL)
        )
);

CREATE INDEX idx_interactions_conversation
    ON interactions (tenant_id, conversation_id, interaction_number DESC);

CREATE INDEX idx_interactions_created
    ON interactions (tenant_id, created_at DESC);

CREATE INDEX idx_interactions_status
    ON interactions (tenant_id, status, created_at DESC);

-- ============================================================
-- 3. Link messages to interactions
-- Nullable for historical message compatibility.
-- Composite FK ensures interaction belongs to same conversation.
-- ============================================================

ALTER TABLE messages
    ADD COLUMN interaction_id UUID;

ALTER TABLE messages
    ADD CONSTRAINT fk_messages_interaction
    FOREIGN KEY (tenant_id, conversation_id, interaction_id)
    REFERENCES interactions (tenant_id, conversation_id, id)
    ON DELETE CASCADE;

CREATE INDEX idx_messages_interaction
    ON messages (tenant_id, interaction_id, id)
    WHERE interaction_id IS NOT NULL;

-- ============================================================
-- 4. Link model usage to interactions
-- Nullable for historical usage compatibility.
-- Existing request/reservation relationship is preserved.
-- ============================================================

ALTER TABLE model_usage_records
    ADD COLUMN interaction_id UUID,
    ADD COLUMN latency_ms BIGINT
        CHECK (latency_ms IS NULL OR latency_ms >= 0);

ALTER TABLE model_usage_records
    ADD CONSTRAINT fk_model_usage_interaction
    FOREIGN KEY (tenant_id, interaction_id)
    REFERENCES interactions (tenant_id, id)
    ON DELETE SET NULL (interaction_id);

CREATE INDEX idx_model_usage_interaction
    ON model_usage_records (tenant_id, interaction_id, created_at)
    WHERE interaction_id IS NOT NULL;

-- ============================================================
-- 5. Retrieval runs
-- One record per retrieval execution.
-- ============================================================

CREATE TABLE retrieval_runs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    tenant_id TEXT NOT NULL DEFAULT 'hamilton-city',
    interaction_id UUID NOT NULL,

    retrieval_method TEXT NOT NULL
        CHECK (
            retrieval_method IN (
                'hybrid',
                'semantic',
                'keyword'
            )
        ),

    embedding_model TEXT,

    candidate_limit INTEGER NOT NULL
        CHECK (candidate_limit > 0),

    final_limit INTEGER NOT NULL
        CHECK (final_limit > 0),

    semantic_count INTEGER NOT NULL DEFAULT 0
        CHECK (semantic_count >= 0),

    keyword_count INTEGER NOT NULL DEFAULT 0
        CHECK (keyword_count >= 0),

    fused_count INTEGER NOT NULL DEFAULT 0
        CHECK (fused_count >= 0),

    selected_count INTEGER NOT NULL DEFAULT 0
        CHECK (selected_count >= 0),

    latency_ms BIGINT
        CHECK (latency_ms IS NULL OR latency_ms >= 0),

    filters JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT retrieval_runs_tenant_id_id_key
        UNIQUE (tenant_id, id),

    CONSTRAINT fk_retrieval_runs_interaction
        FOREIGN KEY (tenant_id, interaction_id)
        REFERENCES interactions (tenant_id, id)
        ON DELETE CASCADE
);

CREATE INDEX idx_retrieval_runs_interaction
    ON retrieval_runs (tenant_id, interaction_id, created_at);

CREATE INDEX idx_retrieval_runs_created
    ON retrieval_runs (tenant_id, created_at DESC);

-- ============================================================
-- 6. Retrieval results
-- Records the chunk ranking at every retrieval stage.
--
-- chunk_id deliberately has NO FK to document_chunks.
-- Historical telemetry must survive knowledge-base re-ingestion.
-- ============================================================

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

-- ============================================================
-- 7. Enable and force tenant RLS
-- ============================================================

ALTER TABLE interactions ENABLE ROW LEVEL SECURITY;
ALTER TABLE interactions FORCE ROW LEVEL SECURITY;

CREATE POLICY interactions_tenant_isolation
    ON interactions
    USING (
        tenant_id = current_setting('app.tenant_id', true)
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
    );

ALTER TABLE retrieval_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE retrieval_runs FORCE ROW LEVEL SECURITY;

CREATE POLICY retrieval_runs_tenant_isolation
    ON retrieval_runs
    USING (
        tenant_id = current_setting('app.tenant_id', true)
    )
    WITH CHECK (
        tenant_id = current_setting('app.tenant_id', true)
    );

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

-- ============================================================
-- 8. Runtime permissions
-- ============================================================

GRANT SELECT, INSERT
    ON conversations TO hamilton_runtime;

GRANT UPDATE (total_input_tokens, total_output_tokens)
    ON conversations TO hamilton_runtime;

GRANT SELECT, INSERT
    ON interactions TO hamilton_runtime;

GRANT UPDATE (status, input_tokens, output_tokens, completed_at)
    ON interactions TO hamilton_runtime;

GRANT SELECT, INSERT
    ON retrieval_runs TO hamilton_runtime;

GRANT SELECT, INSERT
    ON retrieval_results TO hamilton_runtime;

GRANT SELECT, INSERT
    ON messages TO hamilton_runtime;

GRANT SELECT, INSERT
    ON model_usage_records TO hamilton_runtime;

-- The ingestion role receives no permissions on these new tables.
-- Model usage records remain immutable after insertion.

-- End migration 008.
