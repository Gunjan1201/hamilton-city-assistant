-- Create a separate parent-child retrieval structure.
-- Existing flat retrieval tables remain unchanged.

CREATE TABLE document_parent_sections (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    source_document_id BIGINT NOT NULL
        REFERENCES source_documents(id)
        ON DELETE CASCADE,

    section_index INTEGER NOT NULL
        CHECK (section_index >= 0),

    heading TEXT NOT NULL
        CHECK (LENGTH(TRIM(heading)) > 0),

    heading_level SMALLINT NOT NULL
        CHECK (heading_level BETWEEN 1 AND 6),

    heading_path TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],

    content TEXT NOT NULL
        CHECK (LENGTH(TRIM(content)) > 0),

    start_char INTEGER NOT NULL
        CHECK (start_char >= 0),

    end_char INTEGER NOT NULL
        CHECK (end_char > start_char),

    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_document_parent_sections_position
        UNIQUE (source_document_id, section_index),

    CONSTRAINT uq_document_parent_sections_id_source
        UNIQUE (id, source_document_id)
);

CREATE INDEX idx_document_parent_sections_source_document
    ON document_parent_sections (source_document_id, section_index);


CREATE TABLE document_child_chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    parent_section_id BIGINT NOT NULL,

    source_document_id BIGINT NOT NULL,

    child_index INTEGER NOT NULL
        CHECK (child_index >= 0),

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

    CONSTRAINT fk_document_child_chunks_parent_source
        FOREIGN KEY (parent_section_id, source_document_id)
        REFERENCES document_parent_sections (id, source_document_id)
        ON DELETE CASCADE,

    CONSTRAINT uq_document_child_chunks_position
        UNIQUE (parent_section_id, child_index)
);

CREATE INDEX idx_document_child_chunks_parent
    ON document_child_chunks (parent_section_id, child_index);

CREATE INDEX idx_document_child_chunks_source_document
    ON document_child_chunks (source_document_id);


CREATE TABLE document_child_embeddings (
    child_chunk_id BIGINT NOT NULL
        REFERENCES document_child_chunks(id)
        ON DELETE CASCADE,

    embedding_model TEXT NOT NULL
        CHECK (LENGTH(TRIM(embedding_model)) > 0),

    embedding vector(1536) NOT NULL,

    dimensions SMALLINT NOT NULL DEFAULT 1536
        CHECK (dimensions = 1536),

    token_count INTEGER NOT NULL
        CHECK (token_count >= 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT pk_document_child_embeddings
        PRIMARY KEY (child_chunk_id, embedding_model)
);

CREATE INDEX idx_document_child_embeddings_vector
    ON document_child_embeddings
    USING hnsw (embedding vector_cosine_ops);

CREATE INDEX idx_document_child_embeddings_model
    ON document_child_embeddings (embedding_model);


-- Keyword search operates on child chunks.
CREATE INDEX idx_document_child_chunks_search_vector
    ON document_child_chunks
    USING GIN (to_tsvector('english', content));


-- The runtime role can retrieve hierarchical content but cannot modify it.
GRANT SELECT ON document_parent_sections TO hamilton_runtime;
GRANT SELECT ON document_child_chunks TO hamilton_runtime;
GRANT SELECT ON document_child_embeddings TO hamilton_runtime;
