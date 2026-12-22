import hashlib
import os
from collections.abc import Callable, Iterator
from urllib.parse import unquote, urlparse
from uuid import uuid4

import psycopg
import pytest

from hamilton_assistant.embeddings import EmbeddingResult
from hamilton_assistant.ingestion import hierarchical_repository
from hamilton_assistant.ingestion.hierarchical_models import (
    ChildChunk,
    HierarchicalDocument,
    ParentSection,
)
from hamilton_assistant.ingestion.hierarchical_repository import (
    HierarchicalRepository,
)


@pytest.fixture
def local_database_url() -> str:
    """Require an explicitly configured local test database."""
    database_url = os.getenv("LOCAL_TEST_DATABASE_URL")

    if not database_url:
        pytest.fail("LOCAL_TEST_DATABASE_URL is required for these integration tests.")

    parsed = urlparse(database_url)

    if (
        parsed.scheme not in {"postgres", "postgresql"}
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.port != 5433
        or parsed.path.lstrip("/") != "hamilton_assistant"
        or unquote(parsed.username or "") != "hamilton_app"
    ):
        pytest.fail(
            "Integration tests are restricted to the local "
            "hamilton_assistant database on port 5433."
        )

    return database_url


@pytest.fixture
def connection_factory(
    local_database_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[], psycopg.Connection]:
    """Route repository connections exclusively to the local database."""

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


@pytest.fixture
def source_document_id(
    connection_factory: Callable[[], psycopg.Connection],
) -> Iterator[int]:
    """Create and clean up an isolated source document."""
    source_url = f"https://integration-test.local/{uuid4().hex}"
    content = "Hierarchical repository integration test document."
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

    with connection_factory() as connection:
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
                "Hierarchical Integration Test",
                content,
                content_hash,
                psycopg.types.json.Jsonb({"test": True}),
            ),
        ).fetchone()

    assert row is not None
    document_id = row[0]

    yield document_id

    with connection_factory() as connection:
        connection.execute(
            "DELETE FROM source_documents WHERE id = %s",
            (document_id,),
        )


def make_section(
    section_index: int,
    heading: str,
    content: str,
    *,
    metadata: dict | None = None,
) -> ParentSection:
    return ParentSection(
        section_index=section_index,
        heading=heading,
        heading_level=2,
        heading_path=("Test Document", heading),
        content=content,
        start_char=0,
        end_char=len(content),
        metadata=metadata or {},
    )


def make_child(
    child_index: int,
    content: str,
) -> ChildChunk:
    return ChildChunk(
        child_index=child_index,
        content=content,
        start_char=0,
        end_char=len(content),
    )


def make_document(
    *sections: ParentSection,
) -> HierarchicalDocument:
    return HierarchicalDocument(
        title="Hierarchical Integration Test",
        sections=tuple(sections),
        metadata={"pipeline": "hierarchical-test"},
    )


def test_replace_document_persists_parent_sections_and_children(
    connection_factory: Callable[[], psycopg.Connection],
    source_document_id: int,
) -> None:
    repository = HierarchicalRepository()

    section_one = make_section(
        0,
        "Waste Collection",
        "Garbage collection takes place on the scheduled collection day.",
    )
    section_two = make_section(
        1,
        "Recycling",
        "Recycling materials must be placed in the appropriate container.",
    )

    children = {
        0: [
            make_child(
                0,
                "Garbage collection takes place on the scheduled collection day.",
            )
        ],
        1: [
            make_child(
                0,
                "Recycling materials must be placed in the appropriate container.",
            )
        ],
    }

    inserted_count = repository.replace_document(
        source_document_id,
        make_document(section_one, section_two),
        children,
    )

    assert inserted_count == 2
    assert repository.count_sections(source_document_id) == 2
    assert repository.count_children(source_document_id) == 2

    sections = repository.get_sections(source_document_id)
    stored_children = repository.get_children(source_document_id)

    assert [section.heading for section in sections] == [
        "Waste Collection",
        "Recycling",
    ]
    assert len(stored_children) == 2
    assert stored_children[0].content == children[0][0].content
    assert stored_children[1].content == children[1][0].content


def test_replacing_document_cascades_to_old_children_and_embeddings(
    connection_factory: Callable[[], psycopg.Connection],
    source_document_id: int,
) -> None:
    repository = HierarchicalRepository()

    original_section = make_section(
        0,
        "Original Section",
        "This is the original content.",
    )
    original_child = make_child(
        0,
        "This is the original content.",
    )

    repository.replace_document(
        source_document_id,
        make_document(original_section),
        {0: [original_child]},
    )

    original_children = repository.get_children(source_document_id)
    assert len(original_children) == 1

    original_child_id = original_children[0].id

    embedding = EmbeddingResult(
        model="text-embedding-3-small",
        vector=[0.01] * 1536,
        dimensions=1536,
        token_count=8,
    )

    repository.save_child_embeddings(
        [original_child_id],
        [embedding],
    )

    assert repository.count_child_embeddings("text-embedding-3-small") >= 1

    replacement_section = make_section(
        0,
        "Replacement Section",
        "This is the replacement content.",
    )
    replacement_child = make_child(
        0,
        "This is the replacement content.",
    )

    repository.replace_document(
        source_document_id,
        make_document(replacement_section),
        {0: [replacement_child]},
    )

    assert repository.count_sections(source_document_id) == 1
    assert repository.count_children(source_document_id) == 1

    new_sections = repository.get_sections(source_document_id)
    new_children = repository.get_children(source_document_id)

    assert new_sections[0].heading == "Replacement Section"
    assert new_children[0].content == replacement_child.content
    assert new_children[0].id != original_child_id

    with connection_factory() as connection:
        old_embedding_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM document_child_embeddings
            WHERE child_chunk_id = %s
            """,
            (original_child_id,),
        ).fetchone()[0]

    assert old_embedding_count == 0


def test_save_and_retrieve_child_embedding(
    connection_factory: Callable[[], psycopg.Connection],
    source_document_id: int,
) -> None:
    repository = HierarchicalRepository()

    section = make_section(
        0,
        "Drinking Water",
        "The City provides information about drinking water quality.",
    )
    child = make_child(
        0,
        "The City provides information about drinking water quality.",
    )

    repository.replace_document(
        source_document_id,
        make_document(section),
        {0: [child]},
    )

    stored_children = repository.get_children(source_document_id)
    child_id = stored_children[0].id

    vector = [0.01] * 1536

    embedding = EmbeddingResult(
        model="text-embedding-3-small",
        vector=vector,
        dimensions=1536,
        token_count=12,
    )

    saved_count = repository.save_child_embeddings(
        [child_id],
        [embedding],
    )

    assert saved_count == 1
    assert repository.count_child_embeddings("text-embedding-3-small") >= 1

    retrieved = repository.get_child_embedding(
        child_id,
        "text-embedding-3-small",
    )

    assert retrieved is not None
    assert retrieved.child_chunk_id == child_id
    assert retrieved.model == "text-embedding-3-small"
    assert retrieved.dimensions == 1536
    assert retrieved.token_count == 12
    assert len(retrieved.vector) == 1536
    assert retrieved.vector == pytest.approx(vector)

    missing = repository.get_missing_child_ids(
        "text-embedding-3-small",
    )

    assert child_id not in missing


def test_failed_replacement_preserves_existing_document_data(
    connection_factory: Callable[[], psycopg.Connection],
    source_document_id: int,
) -> None:
    repository = HierarchicalRepository()

    original_section = make_section(
        0,
        "Existing Section",
        "This content must survive a failed replacement.",
    )
    original_child = make_child(
        0,
        "This content must survive a failed replacement.",
    )

    repository.replace_document(
        source_document_id,
        make_document(original_section),
        {0: [original_child]},
    )

    original_children = repository.get_children(source_document_id)
    original_child_id = original_children[0].id

    invalid_section = make_section(
        0,
        "Invalid Replacement",
        "This replacement should fail.",
        metadata={"invalid_number": float("nan")},
    )

    with pytest.raises(psycopg.DataError):
        repository.replace_document(
            source_document_id,
            make_document(invalid_section),
            {0: [make_child(0, "This replacement should fail.")]},
        )

    sections_after_failure = repository.get_sections(source_document_id)
    children_after_failure = repository.get_children(source_document_id)

    assert len(sections_after_failure) == 1
    assert sections_after_failure[0].heading == "Existing Section"

    assert len(children_after_failure) == 1
    assert children_after_failure[0].id == original_child_id
    assert (
        children_after_failure[0].content
        == "This content must survive a failed replacement."
    )
