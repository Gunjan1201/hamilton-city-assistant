import hashlib
import os
from urllib.parse import unquote, urlparse
from uuid import uuid4

import psycopg
import pytest
from psycopg.types.json import Jsonb

from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.ingestion import hierarchical_repository
from hamilton_assistant.ingestion.hierarchical_embedding_pipeline import (
    HierarchicalEmbeddingPipeline,
)
from hamilton_assistant.ingestion.hierarchical_models import (
    ChildChunk,
    HierarchicalDocument,
    ParentSection,
)
from hamilton_assistant.ingestion.hierarchical_repository import (
    HierarchicalRepository,
)

MODEL = "hierarchical-integration-test"


class DeterministicEmbeddingProvider:
    """Generate predictable embeddings without external API calls."""

    def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        return [
            EmbeddingResult(
                model=MODEL,
                vector=[0.01] * 1536,
                dimensions=1536,
                token_count=len(text.split()),
            )
            for text in texts
        ]


@pytest.fixture
def local_database_url() -> str:
    database_url = os.getenv("LOCAL_TEST_DATABASE_URL")

    if not database_url:
        pytest.fail("LOCAL_TEST_DATABASE_URL is required.")

    parsed = urlparse(database_url)

    if (
        parsed.scheme not in {"postgres", "postgresql"}
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.port != 5433
        or parsed.path.lstrip("/") != "hamilton_assistant"
        or unquote(parsed.username or "") != "hamilton_app"
    ):
        pytest.fail(
            "Tests are restricted to the local hamilton_assistant "
            "database on port 5433."
        )

    return database_url


@pytest.fixture
def local_connection_factory(
    local_database_url: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Return fresh local connections for repository operations."""

    def connect() -> psycopg.Connection:
        return psycopg.connect(
            local_database_url,
            sslmode="disable",
        )

    monkeypatch.setattr(
        hierarchical_repository,
        "get_ingestion_connection",
        connect,
    )

    return connect


def test_hierarchical_embedding_pipeline_persists_embeddings(
    local_connection_factory,
) -> None:
    source_url = f"https://integration-test.local/{uuid4().hex}"
    content = (
        "The City provides information about waste collection and recycling services."
    )
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

    document_id = None

    try:
        with local_connection_factory() as connection:
            row = connection.execute(
                """
                INSERT INTO source_documents (
                    source_url,
                    title,
                    content,
                    content_hash,
                    source_metadata
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    source_url,
                    "Hierarchical Embedding Integration Test",
                    content,
                    content_hash,
                    Jsonb({"test": True}),
                ),
            ).fetchone()

            assert row is not None
            document_id = row[0]

        section_content = (
            "Waste collection takes place on the scheduled collection day."
        )

        section = ParentSection(
            section_index=0,
            heading="Waste Collection",
            heading_level=2,
            heading_path=("Test Document", "Waste Collection"),
            content=section_content,
            start_char=0,
            end_char=len(section_content),
        )

        child = ChildChunk(
            child_index=0,
            content=section_content,
            start_char=0,
            end_char=len(section_content),
        )

        repository = HierarchicalRepository()

        repository.replace_document(
            document_id,
            HierarchicalDocument(
                title="Hierarchical Embedding Integration Test",
                sections=(section,),
            ),
            {0: [child]},
        )

        stored_children = repository.get_children(document_id)
        assert len(stored_children) == 1

        child_id = stored_children[0].id

        pipeline = HierarchicalEmbeddingPipeline(
            provider=DeterministicEmbeddingProvider(),
            repository=repository,
            batch_size=10,
        )

        dry_run_result = pipeline.run(
            model=MODEL,
            dry_run=True,
        )

        assert dry_run_result.chunks_found >= 1
        assert dry_run_result.chunks_processed == 0

        result = pipeline.run(model=MODEL)

        assert result.dry_run is False
        assert result.chunks_processed >= 1
        assert result.batches_processed >= 1
        assert result.total_tokens > 0

        stored_embedding = repository.get_child_embedding(
            child_id,
            MODEL,
        )

        assert stored_embedding is not None
        assert stored_embedding.child_chunk_id == child_id
        assert stored_embedding.model == MODEL
        assert stored_embedding.dimensions == 1536
        assert len(stored_embedding.vector) == 1536

        remaining = repository.count_missing_children(MODEL)
        assert remaining == 0

        second_run = pipeline.run(model=MODEL)

        assert second_run.chunks_found == 0
        assert second_run.chunks_processed == 0
        assert second_run.batches_processed == 0

    finally:
        if document_id is not None:
            with local_connection_factory() as connection:
                connection.execute(
                    "DELETE FROM source_documents WHERE id = %s",
                    (document_id,),
                )
