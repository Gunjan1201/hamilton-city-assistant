
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from hamilton_assistant.backends.langchain.vector_store import (
    DEFAULT_LANGCHAIN_TABLE,
    DEFAULT_VECTOR_DIMENSIONS,
    LangChainCityVectorStore,
    LangChainVectorStoreError,
)


def make_document(
    *,
    source_id: str = "source-123",
    chunk_index: int = 0,
    content: str = "City of Hamilton waste collection information.",
) -> Document:
    return Document(
        page_content=content,
        metadata={
            "source_id": source_id,
            "source_url": "https://www.hamilton.ca/example",
            "title": "Example City page",
            "category": "waste",
            "chunk_index": chunk_index,
            "chunk_count": 3,
        },
    )


@pytest.fixture
def vector_store():
    engine = MagicMock()
    store = MagicMock()

    adapter = LangChainCityVectorStore(
        engine=engine,
        vector_store=store,
    )

    return adapter, engine, store


def test_chunk_id_is_deterministic():
    document = make_document()

    first_id = LangChainCityVectorStore._chunk_id(document)
    second_id = LangChainCityVectorStore._chunk_id(document)

    assert first_id == second_id


def test_different_chunks_have_different_ids():
    first = make_document(chunk_index=0)
    second = make_document(chunk_index=1)

    assert (
        LangChainCityVectorStore._chunk_id(first)
        != LangChainCityVectorStore._chunk_id(second)
    )


def test_different_sources_have_different_ids():
    first = make_document(source_id="source-123")
    second = make_document(source_id="source-456")

    assert (
        LangChainCityVectorStore._chunk_id(first)
        != LangChainCityVectorStore._chunk_id(second)
    )


def test_chunk_id_requires_source_id():
    document = Document(
        page_content="Example content",
        metadata={"chunk_index": 0},
    )

    with pytest.raises(
        LangChainVectorStoreError,
        match="source_id",
    ):
        LangChainCityVectorStore._chunk_id(document)


@pytest.mark.parametrize(
    "chunk_index",
    [-1, 1.5, "0", True, None],
)
def test_chunk_id_requires_valid_chunk_index(chunk_index):
    document = make_document(chunk_index=0)
    document.metadata["chunk_index"] = chunk_index

    with pytest.raises(
        LangChainVectorStoreError,
        match="chunk_index",
    ):
        LangChainCityVectorStore._chunk_id(document)


def test_add_documents_delegates_with_deterministic_ids(vector_store):
    adapter, _, store = vector_store

    documents = [
        make_document(chunk_index=0),
        make_document(chunk_index=1),
    ]

    store.add_documents.return_value = ["id-1", "id-2"]

    result = adapter.add_documents(documents)

    call = store.add_documents.call_args

    assert call.kwargs["documents"] == documents
    assert call.kwargs["ids"] == [
        LangChainCityVectorStore._chunk_id(document)
        for document in documents
    ]
    assert result == ["id-1", "id-2"]


def test_add_documents_returns_empty_list_for_empty_input(vector_store):
    adapter, _, store = vector_store

    assert adapter.add_documents([]) == []
    store.add_documents.assert_not_called()


def test_add_documents_rejects_duplicate_chunk_ids(vector_store):
    adapter, _, store = vector_store

    documents = [
        make_document(chunk_index=0),
        make_document(chunk_index=0),
    ]

    with pytest.raises(
        LangChainVectorStoreError,
        match="Duplicate",
    ):
        adapter.add_documents(documents)

    store.add_documents.assert_not_called()


def test_add_documents_rejects_empty_content(vector_store):
    adapter, _, store = vector_store

    document = make_document(content="   ")

    with pytest.raises(
        LangChainVectorStoreError,
        match="empty document",
    ):
        adapter.add_documents([document])

    store.add_documents.assert_not_called()


def test_similarity_search_delegates_arguments(vector_store):
    adapter, _, store = vector_store

    expected = [make_document()]
    store.similarity_search.return_value = expected

    result = adapter.similarity_search(
        "When is waste collection?",
        k=5,
        filter={"category": "waste"},
    )

    store.similarity_search.assert_called_once_with(
        query="When is waste collection?",
        k=5,
        filter={"category": "waste"},
    )

    assert result == expected


def test_similarity_search_rejects_empty_query(vector_store):
    adapter, _, store = vector_store

    with pytest.raises(ValueError, match="query"):
        adapter.similarity_search("   ")

    store.similarity_search.assert_not_called()


def test_similarity_search_rejects_invalid_k(vector_store):
    adapter, _, store = vector_store

    with pytest.raises(ValueError, match="k"):
        adapter.similarity_search("waste collection", k=0)

    store.similarity_search.assert_not_called()


def test_initialize_table_uses_safe_configuration():
    engine = MagicMock()

    LangChainCityVectorStore.initialize_table(engine)

    engine.init_vectorstore_table.assert_called_once_with(
        table_name=DEFAULT_LANGCHAIN_TABLE,
        vector_size=DEFAULT_VECTOR_DIMENSIONS,
        schema_name="public",
        content_column="content",
        embedding_column="embedding",
        id_column="langchain_id",
        metadata_json_column="langchain_metadata",
        store_metadata=True,
        overwrite_existing=False,
    )


def test_initialize_table_rejects_invalid_dimensions():
    engine = MagicMock()

    with pytest.raises(ValueError, match="positive"):
        LangChainCityVectorStore.initialize_table(
            engine,
            vector_dimensions=0,
        )

    engine.init_vectorstore_table.assert_not_called()


def test_initialize_table_rejects_empty_table_name():
    engine = MagicMock()

    with pytest.raises(ValueError, match="Table name"):
        LangChainCityVectorStore.initialize_table(
            engine,
            table_name=" ",
        )

    engine.init_vectorstore_table.assert_not_called()


def test_connect_creates_vector_store():
    engine = MagicMock()
    embedding_service = MagicMock()

    expected_store = MagicMock()

    with patch(
        "hamilton_assistant.backends.langchain.vector_store."
        "PGVectorStore.create_sync",
        return_value=expected_store,
    ) as create_sync:
        adapter = LangChainCityVectorStore.connect(
            engine=engine,
            embedding_service=embedding_service,
            k=6,
        )

    create_sync.assert_called_once_with(
        engine=engine,
        embedding_service=embedding_service,
        table_name=DEFAULT_LANGCHAIN_TABLE,
        schema_name="public",
        content_column="content",
        embedding_column="embedding",
        id_column="langchain_id",
        metadata_json_column="langchain_metadata",
        k=6,
    )

    assert adapter.engine is engine
    assert adapter.vector_store is expected_store
    assert adapter.table_name == DEFAULT_LANGCHAIN_TABLE


def test_connect_rejects_invalid_k():
    engine = MagicMock()
    embedding_service = MagicMock()

    with patch(
        "hamilton_assistant.backends.langchain.vector_store."
        "PGVectorStore.create_sync",
    ) as create_sync:
        with pytest.raises(ValueError, match="k"):
            LangChainCityVectorStore.connect(
                engine=engine,
                embedding_service=embedding_service,
                k=0,
            )

    create_sync.assert_not_called()
