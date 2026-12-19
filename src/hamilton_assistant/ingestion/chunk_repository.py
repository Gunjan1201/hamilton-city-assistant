
import hashlib
from dataclasses import dataclass
from typing import Any

from psycopg.types.json import Jsonb

from hamilton_assistant.db.connection import get_admin_connection
from hamilton_assistant.ingestion.chunker import DocumentChunk
from hamilton_assistant.ingestion.repository import DocumentNotFoundError


@dataclass(frozen=True)
class StoredDocumentChunk:
    """A document chunk retrieved from the database."""

    id: int
    source_document_id: int
    chunk_index: int
    content: str
    start_char: int
    end_char: int
    metadata: dict[str, Any]
    content_hash: str


class ChunkRepository:
    """Persist and retrieve chunks belonging to source documents."""

    def replace_chunks(
        self,
        document_id: int,
        chunks: list[DocumentChunk],
    ) -> int:
        """
        Replace all chunks for a source document in one transaction.

        Source metadata is copied into each chunk's metadata so that
        category and source information remain available during retrieval.
        """

        if not isinstance(document_id, int) or isinstance(document_id, bool):
            raise TypeError("Document ID must be an integer.")

        if document_id <= 0:
            raise ValueError("Document ID must be greater than zero.")

        if not isinstance(chunks, list):
            raise TypeError("Chunks must be provided as a list.")

        if not all(isinstance(chunk, DocumentChunk) for chunk in chunks):
            raise TypeError("Every item must be a DocumentChunk.")

        source_query = """
            SELECT source_url, title, source_metadata
            FROM source_documents
            WHERE id = %s
        """

        delete_query = """
            DELETE FROM document_chunks
            WHERE source_document_id = %s
        """

        insert_query = """
            INSERT INTO document_chunks (
                source_document_id,
                chunk_index,
                content,
                start_char,
                end_char,
                metadata,
                content_hash
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """

        with get_admin_connection() as connection:
            source = connection.execute(
                source_query,
                (document_id,),
            ).fetchone()

            if source is None:
                raise DocumentNotFoundError(
                    f"Source document {document_id} was not found."
                )

            source_url, title, source_metadata = source
            source_metadata = source_metadata or {}

            category = source_metadata.get("category")

            rows = []

            for chunk in chunks:
                chunk_metadata = {
                    "source_document_id": document_id,
                    "source_url": source_url,
                    "title": title,
                    "category": category,
                    "chunk_index": chunk.chunk_index,
                }

                content_hash = hashlib.sha256(
                    chunk.content.encode("utf-8")
                ).hexdigest()

                rows.append(
                    (
                        document_id,
                        chunk.chunk_index,
                        chunk.content,
                        chunk.start_char,
                        chunk.end_char,
                        Jsonb(chunk_metadata),
                        content_hash,
                    )
                )

            connection.execute(delete_query, (document_id,))

            if rows:
                connection.cursor().executemany(insert_query, rows)

        return len(rows)

    def get_chunks(
        self,
        document_id: int,
    ) -> list[StoredDocumentChunk]:
        """Retrieve all chunks for a document in their original order."""

        query = """
            SELECT
                id,
                source_document_id,
                chunk_index,
                content,
                start_char,
                end_char,
                metadata,
                content_hash
            FROM document_chunks
            WHERE source_document_id = %s
            ORDER BY chunk_index
        """

        with get_admin_connection() as connection:
            rows = connection.execute(query, (document_id,)).fetchall()

        return [
            StoredDocumentChunk(
                id=row[0],
                source_document_id=row[1],
                chunk_index=row[2],
                content=row[3],
                start_char=row[4],
                end_char=row[5],
                metadata=row[6],
                content_hash=row[7].strip(),
            )
            for row in rows
        ]

    def count_chunks(self, document_id: int) -> int:
        """Return the number of stored chunks for a document."""

        query = """
            SELECT COUNT(*)
            FROM document_chunks
            WHERE source_document_id = %s
        """

        with get_admin_connection() as connection:
            row = connection.execute(query, (document_id,)).fetchone()

        return row[0]
