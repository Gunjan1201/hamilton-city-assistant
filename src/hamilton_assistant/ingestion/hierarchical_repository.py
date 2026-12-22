import hashlib
from dataclasses import dataclass
from typing import Any

from psycopg.types.json import Jsonb

from hamilton_assistant.db.connection import get_ingestion_connection
from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.ingestion.hierarchical_models import (
    ChildChunk,
    HierarchicalDocument,
)
from hamilton_assistant.ingestion.repository import DocumentNotFoundError


@dataclass(frozen=True)
class StoredParentSection:
    """A parent section retrieved from the database."""

    id: int
    source_document_id: int
    section_index: int
    heading: str
    heading_level: int
    heading_path: tuple[str, ...]
    content: str
    start_char: int
    end_char: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class StoredChildChunk:
    """A child chunk retrieved from the database."""

    id: int
    parent_section_id: int
    source_document_id: int
    child_index: int
    content: str
    start_char: int
    end_char: int
    metadata: dict[str, Any]
    content_hash: str


@dataclass(frozen=True)
class StoredChildEmbedding:
    """An embedding retrieved for a child chunk."""

    child_chunk_id: int
    model: str
    vector: list[float]
    dimensions: int
    token_count: int


class HierarchicalRepository:
    """Persist and retrieve parent sections, child chunks, and embeddings."""

    @staticmethod
    def _validate_document_id(document_id: int) -> None:
        if not isinstance(document_id, int) or isinstance(document_id, bool):
            raise TypeError("Document ID must be an integer.")
        if document_id <= 0:
            raise ValueError("Document ID must be greater than zero.")

    @staticmethod
    def _validate_model(model: str) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

    def replace_document(
        self,
        document_id: int,
        document: HierarchicalDocument,
        children_by_section: dict[int, list[ChildChunk]],
    ) -> int:
        """
        Replace all hierarchical content for a source document.

        Parent sections and their children are inserted in one transaction.
        Existing child embeddings are removed through database cascades.
        Returns the number of inserted child chunks.
        """
        self._validate_document_id(document_id)

        if not isinstance(document, HierarchicalDocument):
            raise TypeError("Document must be a HierarchicalDocument.")

        if not isinstance(children_by_section, dict):
            raise TypeError("Children must be provided as a dictionary.")

        section_indexes = [section.section_index for section in document.sections]

        if len(section_indexes) != len(set(section_indexes)):
            raise ValueError("Parent section indexes must be unique.")

        expected_indexes = set(section_indexes)

        if set(children_by_section) - expected_indexes:
            raise ValueError("Child chunks reference an unknown parent section.")

        for children in children_by_section.values():
            if not isinstance(children, list):
                raise TypeError("Each section's children must be provided as a list.")

            if not all(isinstance(child, ChildChunk) for child in children):
                raise TypeError("Every child must be a ChildChunk.")

            child_indexes = [child.child_index for child in children]
            if len(child_indexes) != len(set(child_indexes)):
                raise ValueError("Child indexes must be unique within each section.")

        source_query = """
            SELECT source_url, title, source_metadata
            FROM source_documents
            WHERE id = %s
        """

        delete_query = """
            DELETE FROM document_parent_sections
            WHERE source_document_id = %s
        """

        insert_parent_query = """
            INSERT INTO document_parent_sections (
                source_document_id,
                section_index,
                heading,
                heading_level,
                heading_path,
                content,
                start_char,
                end_char,
                metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """

        insert_child_query = """
            INSERT INTO document_child_chunks (
                parent_section_id,
                source_document_id,
                child_index,
                content,
                start_char,
                end_char,
                metadata,
                content_hash
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """

        inserted_children = 0

        with get_ingestion_connection() as connection:
            source = connection.execute(
                source_query,
                (document_id,),
            ).fetchone()

            if source is None:
                raise DocumentNotFoundError(
                    f"Source document {document_id} was not found."
                )

            source_url, source_title, source_metadata = source
            source_metadata = source_metadata or {}
            category = source_metadata.get("category")

            connection.execute(delete_query, (document_id,))

            for section in document.sections:
                parent_metadata = {
                    **document.metadata,
                    **section.metadata,
                    "source_document_id": document_id,
                    "source_url": source_url,
                    "title": source_title,
                    "category": category,
                    "section_index": section.section_index,
                    "heading": section.heading,
                    "heading_level": section.heading_level,
                    "heading_path": list(section.heading_path),
                }

                parent_row = connection.execute(
                    insert_parent_query,
                    (
                        document_id,
                        section.section_index,
                        section.heading,
                        section.heading_level,
                        list(section.heading_path),
                        section.content,
                        section.start_char,
                        section.end_char,
                        Jsonb(parent_metadata),
                    ),
                ).fetchone()

                if parent_row is None:
                    raise RuntimeError("Database did not return a parent section ID.")

                parent_id = parent_row[0]
                child_rows = []

                for child in children_by_section.get(section.section_index, []):
                    child_metadata = {
                        "source_document_id": document_id,
                        "source_url": source_url,
                        "title": source_title,
                        "category": category,
                        "section_index": section.section_index,
                        "heading": section.heading,
                        "heading_path": list(section.heading_path),
                        "child_index": child.child_index,
                    }

                    content_hash = hashlib.sha256(
                        child.content.encode("utf-8")
                    ).hexdigest()

                    child_rows.append(
                        (
                            parent_id,
                            document_id,
                            child.child_index,
                            child.content,
                            child.start_char,
                            child.end_char,
                            Jsonb(child_metadata),
                            content_hash,
                        )
                    )

                if child_rows:
                    connection.cursor().executemany(
                        insert_child_query,
                        child_rows,
                    )
                    inserted_children += len(child_rows)

        return inserted_children

    def get_sections(self, document_id: int) -> list[StoredParentSection]:
        """Retrieve parent sections in document order."""
        self._validate_document_id(document_id)

        query = """
            SELECT
                id,
                source_document_id,
                section_index,
                heading,
                heading_level,
                heading_path,
                content,
                start_char,
                end_char,
                metadata
            FROM document_parent_sections
            WHERE source_document_id = %s
            ORDER BY section_index
        """

        with get_ingestion_connection() as connection:
            rows = connection.execute(query, (document_id,)).fetchall()

        return [
            StoredParentSection(
                id=row[0],
                source_document_id=row[1],
                section_index=row[2],
                heading=row[3],
                heading_level=row[4],
                heading_path=tuple(row[5]),
                content=row[6],
                start_char=row[7],
                end_char=row[8],
                metadata=row[9],
            )
            for row in rows
        ]

    def get_children(self, document_id: int) -> list[StoredChildChunk]:
        """Retrieve all child chunks for a document in parent/child order."""
        self._validate_document_id(document_id)

        query = """
            SELECT
                child.id,
                child.parent_section_id,
                child.source_document_id,
                child.child_index,
                child.content,
                child.start_char,
                child.end_char,
                child.metadata,
                child.content_hash
            FROM document_child_chunks AS child
            JOIN document_parent_sections AS parent
                ON parent.id = child.parent_section_id
            WHERE child.source_document_id = %s
            ORDER BY parent.section_index, child.child_index
        """

        with get_ingestion_connection() as connection:
            rows = connection.execute(query, (document_id,)).fetchall()

        return [
            StoredChildChunk(
                id=row[0],
                parent_section_id=row[1],
                source_document_id=row[2],
                child_index=row[3],
                content=row[4],
                start_char=row[5],
                end_char=row[6],
                metadata=row[7],
                content_hash=row[8].strip(),
            )
            for row in rows
        ]

    def count_sections(self, document_id: int) -> int:
        """Count parent sections belonging to a document."""
        self._validate_document_id(document_id)

        with get_ingestion_connection() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*)
                FROM document_parent_sections
                WHERE source_document_id = %s
                """,
                (document_id,),
            ).fetchone()

        return row[0]

    def count_children(self, document_id: int) -> int:
        """Count child chunks belonging to a document."""
        self._validate_document_id(document_id)

        with get_ingestion_connection() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*)
                FROM document_child_chunks
                WHERE source_document_id = %s
                """,
                (document_id,),
            ).fetchone()

        return row[0]

    def save_child_embeddings(
        self,
        child_ids: list[int],
        embeddings: list[EmbeddingResult],
    ) -> int:
        """Save or update embeddings for existing child chunks."""
        if not isinstance(child_ids, list):
            raise TypeError("Child IDs must be provided as a list.")

        if not isinstance(embeddings, list):
            raise TypeError("Embeddings must be provided as a list.")

        if len(child_ids) != len(embeddings):
            raise ValueError(
                "The number of child IDs must match the number of embeddings."
            )

        if not all(
            isinstance(child_id, int) and not isinstance(child_id, bool)
            for child_id in child_ids
        ):
            raise TypeError("Every child ID must be an integer.")

        if any(child_id <= 0 for child_id in child_ids):
            raise ValueError("Child IDs must be greater than zero.")

        if len(set(child_ids)) != len(child_ids):
            raise ValueError("Child IDs must be unique.")

        if not all(isinstance(item, EmbeddingResult) for item in embeddings):
            raise TypeError("Every embedding must be an EmbeddingResult.")

        if not child_ids:
            return 0

        for embedding in embeddings:
            if embedding.dimensions != 1536:
                raise ValueError(
                    "Embedding dimensions must be 1536 for database storage."
                )

        query = """
            INSERT INTO document_child_embeddings (
                child_chunk_id,
                embedding_model,
                embedding,
                dimensions,
                token_count
            )
            VALUES (%s, %s, %s::vector, %s, %s)
            ON CONFLICT (child_chunk_id, embedding_model)
            DO UPDATE SET
                embedding = EXCLUDED.embedding,
                dimensions = EXCLUDED.dimensions,
                token_count = EXCLUDED.token_count,
                created_at = NOW()
        """

        rows = [
            (
                child_id,
                embedding.model,
                "[" + ",".join(str(value) for value in embedding.vector) + "]",
                embedding.dimensions,
                embedding.token_count,
            )
            for child_id, embedding in zip(child_ids, embeddings, strict=True)
        ]

        with get_ingestion_connection() as connection:
            existing_count = connection.execute(
                """
                SELECT COUNT(*)
                FROM document_child_chunks
                WHERE id = ANY(%s)
                """,
                (child_ids,),
            ).fetchone()[0]

            if existing_count != len(child_ids):
                raise ValueError("One or more child IDs do not exist.")

            connection.cursor().executemany(query, rows)

        return len(rows)

    def get_child_embedding(
        self,
        child_id: int,
        model: str,
    ) -> StoredChildEmbedding | None:
        """Retrieve an embedding for a child chunk and model."""
        if not isinstance(child_id, int) or isinstance(child_id, bool):
            raise TypeError("Child ID must be an integer.")
        if child_id <= 0:
            raise ValueError("Child ID must be greater than zero.")

        self._validate_model(model)

        query = """
            SELECT
                child_chunk_id,
                embedding_model,
                embedding::text,
                dimensions,
                token_count
            FROM document_child_embeddings
            WHERE child_chunk_id = %s
              AND embedding_model = %s
        """

        with get_ingestion_connection() as connection:
            row = connection.execute(query, (child_id, model)).fetchone()

        if row is None:
            return None

        vector_text = row[2].strip("[]")
        vector = (
            [float(value) for value in vector_text.split(",")] if vector_text else []
        )

        return StoredChildEmbedding(
            child_chunk_id=row[0],
            model=row[1],
            vector=vector,
            dimensions=row[3],
            token_count=row[4],
        )

    def get_missing_child_ids(
        self,
        model: str,
        limit: int | None = None,
    ) -> list[int]:
        """Find child chunks missing an embedding for a model."""
        self._validate_model(model)

        if limit is not None:
            if not isinstance(limit, int) or isinstance(limit, bool):
                raise TypeError("Limit must be an integer or None.")
            if limit <= 0:
                raise ValueError("Limit must be greater than zero.")

        query = """
            SELECT child.id
            FROM document_child_chunks AS child
            LEFT JOIN document_child_embeddings AS embedding
                ON embedding.child_chunk_id = child.id
                AND embedding.embedding_model = %s
            WHERE embedding.child_chunk_id IS NULL
            ORDER BY child.id
        """

        parameters: tuple[Any, ...] = (model,)

        if limit is not None:
            query += " LIMIT %s"
            parameters = (model, limit)

        with get_ingestion_connection() as connection:
            rows = connection.execute(query, parameters).fetchall()

        return [row[0] for row in rows]

    def get_missing_children(
        self,
        model: str,
        limit: int = 100,
        after_child_id: int = 0,
    ) -> list[tuple[int, str]]:
        """Retrieve unembedded child content in batches."""
        self._validate_model(model)

        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("Limit must be an integer.")
        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        if not isinstance(after_child_id, int) or isinstance(after_child_id, bool):
            raise TypeError("After child ID must be an integer.")
        if after_child_id < 0:
            raise ValueError("After child ID cannot be negative.")

        query = """
            SELECT child.id, child.content
            FROM document_child_chunks AS child
            LEFT JOIN document_child_embeddings AS embedding
                ON embedding.child_chunk_id = child.id
                AND embedding.embedding_model = %s
            WHERE embedding.child_chunk_id IS NULL
              AND child.id > %s
            ORDER BY child.id
            LIMIT %s
        """

        with get_ingestion_connection() as connection:
            rows = connection.execute(
                query,
                (model, after_child_id, limit),
            ).fetchall()

        return [(row[0], row[1]) for row in rows]

    def count_missing_children(self, model: str) -> int:
        """Count child chunks missing embeddings for a model."""
        self._validate_model(model)

        query = """
            SELECT COUNT(*)
            FROM document_child_chunks AS child
            LEFT JOIN document_child_embeddings AS embedding
                ON embedding.child_chunk_id = child.id
                AND embedding.embedding_model = %s
            WHERE embedding.child_chunk_id IS NULL
        """

        with get_ingestion_connection() as connection:
            row = connection.execute(query, (model,)).fetchone()

        return row[0]

    def count_child_embeddings(self, model: str) -> int:
        """Count stored child embeddings for a model."""
        self._validate_model(model)

        with get_ingestion_connection() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*)
                FROM document_child_embeddings
                WHERE embedding_model = %s
                """,
                (model,),
            ).fetchone()

        return row[0]
