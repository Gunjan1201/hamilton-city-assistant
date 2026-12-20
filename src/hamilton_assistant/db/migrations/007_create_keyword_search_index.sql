
-- Enable efficient PostgreSQL full-text keyword search on document chunks.

CREATE INDEX IF NOT EXISTS idx_document_chunks_search_vector
ON document_chunks
USING GIN (to_tsvector('english', content));
