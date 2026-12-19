
CREATE TABLE document_chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    source_document_id BIGINT NOT NULL
        REFERENCES source_documents(id)
        ON DELETE CASCADE,

    chunk_index INTEGER NOT NULL
        CHECK (chunk_index >= 0),

    content TEXT NOT NULL
        CHECK (LENGTH(TRIM(content)) > 0),

    start_char INTEGER NOT NULL
        CHECK (start_char >= 0),

    end_char INTEGER NOT NULL
        CHECK (end_char > start_char),

    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,

    content_hash CHAR(64) NOT NULL
        CHECK (content_hash ~ '^[a-fA-F0-9]{64}$'),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_document_chunks_position
        UNIQUE (source_document_id, chunk_index)
);

CREATE INDEX idx_document_chunks_source_document
    ON document_chunks (source_document_id, chunk_index);

GRANT SELECT
ON document_chunks
TO hamilton_runtime;
