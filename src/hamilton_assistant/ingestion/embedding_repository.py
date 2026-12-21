from dataclasses import dataclass

from hamilton_assistant.db.connection import get_ingestion_connection
from hamilton_assistant.embeddings import EmbeddingResult


@dataclass(frozen=True)
class StoredEmbedding:
    """An embedding retrieved from the database."""

    chunk_id: int
    model: str
    vector: list[float]
    dimensions: int
    token_count: int


class EmbeddingRepository:
    """Store and retrieve document chunk embeddings."""

    def save_embeddings(
        self,
        chunk_ids: list[int],
        embeddings: list[EmbeddingResult],
    ) -> int:
        """Save embeddings for existing chunks in one transaction."""

        if not isinstance(chunk_ids, list):
            raise TypeError("Chunk IDs must be provided as a list.")

        if not isinstance(embeddings, list):
            raise TypeError("Embeddings must be provided as a list.")

        if len(chunk_ids) != len(embeddings):
            raise ValueError(
                "The number of chunk IDs must match the number of embeddings."
            )

        if not all(
            isinstance(chunk_id, int) and not isinstance(chunk_id, bool)
            for chunk_id in chunk_ids
        ):
            raise TypeError("Every chunk ID must be an integer.")

        if any(chunk_id <= 0 for chunk_id in chunk_ids):
            raise ValueError("Chunk IDs must be greater than zero.")

        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Chunk IDs must be unique.")

        if not all(isinstance(embedding, EmbeddingResult) for embedding in embeddings):
            raise TypeError("Every item must be an EmbeddingResult.")

        if not chunk_ids:
            return 0

        for embedding in embeddings:
            if embedding.dimensions != 1536:
                raise ValueError(
                    "Embedding dimensions must be 1536 for database storage."
                )

        query = """
            INSERT INTO document_chunk_embeddings (
                chunk_id,
                embedding_model,
                embedding,
                dimensions,
                token_count
            )
            VALUES (%s, %s, %s::vector, %s, %s)
            ON CONFLICT (chunk_id, embedding_model)
            DO UPDATE SET
                embedding = EXCLUDED.embedding,
                dimensions = EXCLUDED.dimensions,
                token_count = EXCLUDED.token_count,
                created_at = NOW()
        """

        rows = [
            (
                chunk_id,
                embedding.model,
                "[" + ",".join(str(value) for value in embedding.vector) + "]",
                embedding.dimensions,
                embedding.token_count,
            )
            for chunk_id, embedding in zip(
                chunk_ids,
                embeddings,
                strict=True,
            )
        ]

        with get_ingestion_connection() as connection:
            connection.cursor().executemany(query, rows)

            existing_ids = connection.execute(
                """
                SELECT COUNT(*)
                FROM document_chunks
                WHERE id = ANY(%s)
                """,
                (chunk_ids,),
            ).fetchone()[0]

            if existing_ids != len(chunk_ids):
                raise ValueError("One or more chunk IDs do not exist.")

        return len(rows)

    def get_embedding(
        self,
        chunk_id: int,
        model: str,
    ) -> StoredEmbedding | None:
        """Retrieve an embedding for a chunk and model."""

        if not isinstance(chunk_id, int) or isinstance(chunk_id, bool):
            raise TypeError("Chunk ID must be an integer.")

        if chunk_id <= 0:
            raise ValueError("Chunk ID must be greater than zero.")

        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

        query = """
            SELECT
                chunk_id,
                embedding_model,
                embedding::text,
                dimensions,
                token_count
            FROM document_chunk_embeddings
            WHERE chunk_id = %s
              AND embedding_model = %s
        """

        with get_ingestion_connection() as connection:
            row = connection.execute(
                query,
                (chunk_id, model),
            ).fetchone()

        if row is None:
            return None

        vector_text = row[2].strip("[]")

        vector = (
            [float(value) for value in vector_text.split(",")] if vector_text else []
        )

        return StoredEmbedding(
            chunk_id=row[0],
            model=row[1],
            vector=vector,
            dimensions=row[3],
            token_count=row[4],
        )

    def get_missing_chunk_ids(
        self,
        model: str,
        limit: int | None = None,
    ) -> list[int]:
        """Find chunks that do not yet have an embedding for a model."""

        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

        if limit is not None:
            if not isinstance(limit, int) or isinstance(limit, bool):
                raise TypeError("Limit must be an integer or None.")

            if limit <= 0:
                raise ValueError("Limit must be greater than zero.")

        query = """
            SELECT chunks.id
            FROM document_chunks AS chunks
            LEFT JOIN document_chunk_embeddings AS embeddings
                ON embeddings.chunk_id = chunks.id
                AND embeddings.embedding_model = %s
            WHERE embeddings.chunk_id IS NULL
            ORDER BY chunks.id
        """

        parameters: tuple = (model,)

        if limit is not None:
            query += " LIMIT %s"
            parameters = (model, limit)

        with get_ingestion_connection() as connection:
            rows = connection.execute(query, parameters).fetchall()

        return [row[0] for row in rows]

    def get_missing_chunks(
        self,
        model: str,
        limit: int = 100,
        after_chunk_id: int = 0,
    ) -> list[tuple[int, str]]:
        """Retrieve missing chunks after a specific chunk ID."""

        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("Limit must be an integer.")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        if not isinstance(after_chunk_id, int) or isinstance(after_chunk_id, bool):
            raise TypeError("After chunk ID must be an integer.")

        if after_chunk_id < 0:
            raise ValueError("After chunk ID cannot be negative.")

        query = """
            SELECT chunks.id, chunks.content
            FROM document_chunks AS chunks
            LEFT JOIN document_chunk_embeddings AS embeddings
                ON embeddings.chunk_id = chunks.id
                AND embeddings.embedding_model = %s
            WHERE embeddings.chunk_id IS NULL
                AND chunks.id > %s
            ORDER BY chunks.id
            LIMIT %s
        """

        with get_ingestion_connection() as connection:
            rows = connection.execute(
                query,
                (model, after_chunk_id, limit),
            ).fetchall()

        return [(row[0], row[1]) for row in rows]

    def count_missing_chunks(self, model: str) -> int:
        """Count chunks that do not yet have an embedding for a model."""

        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

        query = """
            SELECT COUNT(*)
            FROM document_chunks AS chunks
            LEFT JOIN document_chunk_embeddings AS embeddings
                ON embeddings.chunk_id = chunks.id
                AND embeddings.embedding_model = %s
            WHERE embeddings.chunk_id IS NULL
        """

        with get_ingestion_connection() as connection:
            row = connection.execute(query, (model,)).fetchone()

        return row[0]

    def count_embeddings(self, model: str) -> int:
        """Count stored embeddings for a specific model."""

        if not isinstance(model, str) or not model.strip():
            raise ValueError("Embedding model cannot be empty.")

        query = """
            SELECT COUNT(*)
            FROM document_chunk_embeddings
            WHERE embedding_model = %s
        """

        with get_ingestion_connection() as connection:
            row = connection.execute(query, (model,)).fetchone()

        return row[0]
