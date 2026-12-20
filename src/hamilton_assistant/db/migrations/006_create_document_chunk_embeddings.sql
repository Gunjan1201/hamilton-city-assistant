CREATE TABLE document_chunk_embeddings (
    chunk_id BIGINT NOT NULL
        REFERENCES document_chunks(id)
        ON DELETE CASCADE,

    embedding_model TEXT NOT NULL
        CHECK (LENGTH(TRIM(embedding_model)) > 0),

    embedding vector(1536) NOT NULL,

    dimensions SMALLINT NOT NULL DEFAULT 1536
        CHECK (dimensions = 1536),

    token_count INTEGER NOT NULL
        CHECK (token_count >= 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT pk_document_chunk_embeddings
        PRIMARY KEY (chunk_id, embedding_model)
);

CREATE INDEX idx_document_chunk_embeddings_vector
    ON document_chunk_embeddings
    USING hnsw (embedding vector_cosine_ops);

CREATE INDEX idx_document_chunk_embeddings_model
    ON document_chunk_embeddings (embedding_model);

GRANT SELECT ON document_chunk_embeddings TO hamilton_runtime;
