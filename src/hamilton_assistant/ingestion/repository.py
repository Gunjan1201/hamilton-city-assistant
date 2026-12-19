
from dataclasses import dataclass
from typing import Any

from psycopg.types.json import Jsonb

from hamilton_assistant.db.connection import get_admin_connection


class DocumentNotFoundError(LookupError):
    """Raised when an expected source document does not exist."""


@dataclass(frozen=True)
class ExistingDocument:
    content_hash: str
    etag: str | None
    last_modified: str | None
    id: int | None = None


class SourceDocumentRepository:
    """Persist and retrieve official City webpage records."""

    def get_existing(self, source_url: str) -> ExistingDocument | None:
        """Retrieve an existing document's ID and HTTP caching metadata."""
        query = """
            SELECT id, content_hash, etag, last_modified
            FROM source_documents
            WHERE source_url = %s
        """

        with get_admin_connection() as connection:
            row = connection.execute(query, (source_url,)).fetchone()

        if row is None:
            return None

        return ExistingDocument(
            id=row[0],
            content_hash=row[1].strip(),
            etag=row[2],
            last_modified=row[3],
        )

    def get_content(self, document_id: int) -> str:
        """Retrieve the stored content for an existing source document."""
        query = """
            SELECT content
            FROM source_documents
            WHERE id = %s
        """

        with get_admin_connection() as connection:
            row = connection.execute(
                query,
                (document_id,),
            ).fetchone()

        if row is None:
            raise DocumentNotFoundError(
                f"Source document {document_id} was not found."
            )

        return row[0]

    def save_document(
        self,
        *,
        source_url: str,
        title: str,
        content: str,
        content_hash: str,
        content_type: str | None,
        etag: str | None,
        last_modified: str | None,
        raw_file_path: str,
        processed_file_path: str,
        source_metadata: dict[str, Any] | None = None,
    ) -> int:
        """
        Insert or update a source document.

        updated_at changes only when the content hash changes.
        fetched_at changes whenever a successful fetch is saved.
        """
        query = """
            INSERT INTO source_documents (
                source_url,
                title,
                content,
                content_hash,
                content_type,
                etag,
                last_modified,
                raw_file_path,
                processed_file_path,
                source_metadata,
                fetched_at,
                updated_at,
                is_active
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                clock_timestamp(), clock_timestamp(), TRUE
            )
            ON CONFLICT (source_url)
            DO UPDATE SET
                title = EXCLUDED.title,
                content = EXCLUDED.content,
                content_hash = EXCLUDED.content_hash,
                content_type = EXCLUDED.content_type,
                etag = EXCLUDED.etag,
                last_modified = EXCLUDED.last_modified,
                raw_file_path = EXCLUDED.raw_file_path,
                processed_file_path = EXCLUDED.processed_file_path,
                source_metadata = EXCLUDED.source_metadata,
                fetched_at = clock_timestamp(),
                updated_at = CASE
                    WHEN source_documents.content_hash
                         IS DISTINCT FROM EXCLUDED.content_hash
                    THEN clock_timestamp()
                    ELSE source_documents.updated_at
                END,
                is_active = TRUE
            RETURNING id
        """

        params = (
            source_url,
            title,
            content,
            content_hash,
            content_type,
            etag,
            last_modified,
            raw_file_path,
            processed_file_path,
            Jsonb(source_metadata or {}),
        )

        with get_admin_connection() as connection:
            row = connection.execute(query, params).fetchone()

        if row is None:
            raise RuntimeError("Database did not return the source document ID.")

        return row[0]

    def update_source_metadata(
        self,
        source_url: str,
        source_metadata: dict[str, Any],
    ) -> None:
        """
        Merge metadata into an existing document.

        This operation does not modify content, content hashes, or timestamps.
        """
        if not isinstance(source_metadata, dict):
            raise TypeError("Source metadata must be a dictionary.")

        query = """
            UPDATE source_documents
            SET source_metadata = COALESCE(source_metadata, '{}'::jsonb)
                                  || %s
            WHERE source_url = %s
        """

        with get_admin_connection() as connection:
            cursor = connection.execute(
                query,
                (Jsonb(source_metadata), source_url),
            )

            if cursor.rowcount == 0:
                raise DocumentNotFoundError(
                    f"No existing source document found for: {source_url}"
                )

    def update_extracted_content(
        self,
        *,
        document_id: int,
        title: str,
        content: str,
        content_hash: str,
        processed_file_path: str,
    ) -> None:
        """
        Update extracted content without changing fetch metadata.

        Preserves source metadata, raw HTML path, HTTP caching metadata,
        and fetched_at.
        """
        query = """
            UPDATE source_documents
            SET
                title = %s,
                content = %s,
                content_hash = %s,
                processed_file_path = %s,
                updated_at = CASE
                    WHEN content_hash IS DISTINCT FROM %s
                    THEN clock_timestamp()
                    ELSE updated_at
                END
            WHERE id = %s
        """

        params = (
            title,
            content,
            content_hash,
            processed_file_path,
            content_hash,
            document_id,
        )

        with get_admin_connection() as connection:
            cursor = connection.execute(query, params)

            if cursor.rowcount == 0:
                raise DocumentNotFoundError(
                    f"Source document {document_id} was not found."
                )

    def mark_not_modified(
        self,
        source_url: str,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> None:
        """Update fetch metadata after an HTTP 304 response."""
        query = """
            UPDATE source_documents
            SET
                fetched_at = clock_timestamp(),
                etag = COALESCE(%s, etag),
                last_modified = COALESCE(%s, last_modified)
            WHERE source_url = %s
        """

        with get_admin_connection() as connection:
            cursor = connection.execute(
                query,
                (etag, last_modified, source_url),
            )

            if cursor.rowcount == 0:
                raise DocumentNotFoundError(
                    f"No existing source document found for: {source_url}"
                )
