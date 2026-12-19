
CREATE TABLE daily_token_usage (
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    usage_date DATE NOT NULL,

    daily_limit_tokens BIGINT NOT NULL
        CHECK (daily_limit_tokens > 0),

    used_tokens BIGINT NOT NULL DEFAULT 0
        CHECK (used_tokens >= 0),

    reserved_tokens BIGINT NOT NULL DEFAULT 0
        CHECK (reserved_tokens >= 0),

    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (tenant_id, user_id, usage_date)
);


CREATE TABLE token_reservations (
    tenant_id TEXT NOT NULL,
    request_id UUID NOT NULL,
    user_id TEXT NOT NULL,
    usage_date DATE NOT NULL,

    reserved_tokens BIGINT NOT NULL
        CHECK (reserved_tokens > 0),

    actual_tokens BIGINT
        CHECK (actual_tokens IS NULL OR actual_tokens >= 0),

    status TEXT NOT NULL DEFAULT 'reserved'
        CHECK (status IN ('reserved', 'settled', 'released')),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,

    PRIMARY KEY (tenant_id, request_id),

    CONSTRAINT fk_reservation_daily_usage
        FOREIGN KEY (tenant_id, user_id, usage_date)
        REFERENCES daily_token_usage (
            tenant_id,
            user_id,
            usage_date
        )
);


CREATE TABLE model_usage_records (
    tenant_id TEXT NOT NULL,
    request_id UUID NOT NULL,
    user_id TEXT NOT NULL,

    conversation_id UUID,
    model TEXT NOT NULL,

    input_tokens BIGINT NOT NULL
        CHECK (input_tokens >= 0),

    output_tokens BIGINT NOT NULL
        CHECK (output_tokens >= 0),

    total_tokens BIGINT GENERATED ALWAYS AS (
        input_tokens + output_tokens
    ) STORED,

    estimated_cost_usd NUMERIC(14, 8),

    status TEXT NOT NULL
        CHECK (status IN ('success', 'error', 'interrupted')),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (tenant_id, request_id),

    CONSTRAINT fk_usage_reservation
        FOREIGN KEY (tenant_id, request_id)
        REFERENCES token_reservations (tenant_id, request_id),

    CONSTRAINT chk_usage_cost
        CHECK (
            estimated_cost_usd IS NULL
            OR estimated_cost_usd >= 0
        )
);


CREATE INDEX idx_daily_token_usage_user
    ON daily_token_usage (tenant_id, user_id, usage_date DESC);

CREATE INDEX idx_model_usage_user
    ON model_usage_records (tenant_id, user_id, created_at DESC);


-- Enable and force tenant isolation.

ALTER TABLE daily_token_usage ENABLE ROW LEVEL SECURITY;
ALTER TABLE daily_token_usage FORCE ROW LEVEL SECURITY;

CREATE POLICY daily_token_usage_tenant_isolation
ON daily_token_usage
FOR ALL
USING (
    tenant_id = current_setting('app.tenant_id', true)
)
WITH CHECK (
    tenant_id = current_setting('app.tenant_id', true)
);


ALTER TABLE token_reservations ENABLE ROW LEVEL SECURITY;
ALTER TABLE token_reservations FORCE ROW LEVEL SECURITY;

CREATE POLICY token_reservations_tenant_isolation
ON token_reservations
FOR ALL
USING (
    tenant_id = current_setting('app.tenant_id', true)
)
WITH CHECK (
    tenant_id = current_setting('app.tenant_id', true)
);


ALTER TABLE model_usage_records ENABLE ROW LEVEL SECURITY;
ALTER TABLE model_usage_records FORCE ROW LEVEL SECURITY;

CREATE POLICY model_usage_records_tenant_isolation
ON model_usage_records
FOR ALL
USING (
    tenant_id = current_setting('app.tenant_id', true)
)
WITH CHECK (
    tenant_id = current_setting('app.tenant_id', true)
);


-- Grant the restricted runtime role only the permissions it needs.

GRANT SELECT, INSERT, UPDATE
ON daily_token_usage
TO hamilton_runtime;

GRANT SELECT, INSERT, UPDATE
ON token_reservations
TO hamilton_runtime;

GRANT SELECT, INSERT
ON model_usage_records
TO hamilton_runtime;
