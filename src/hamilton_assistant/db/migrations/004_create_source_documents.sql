
CREATE TABLE source_documents (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    source_url TEXT NOT NULL UNIQUE
        CHECK (source_url ~ '^https?://'),

    title TEXT NOT NULL DEFAULT '',

    content TEXT NOT NULL
        CHECK (LENGTH(TRIM(content)) > 0),

    content_hash CHAR(64) NOT NULL
        CHECK (content_hash ~ '^[a-fA-F0-9]{64}$'),

    content_type TEXT,

    etag TEXT,
    last_modified TEXT,

    raw_file_path TEXT,
    processed_file_path TEXT,

    source_metadata JSONB NOT NULL DEFAULT '{}'::JSONB,

    fetched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE INDEX idx_source_documents_active
    ON source_documents (id)
    WHERE is_active = TRUE;

CREATE INDEX idx_source_documents_updated
    ON source_documents (updated_at DESC);

GRANT SELECT
ON source_documents
TO hamilton_runtime;

