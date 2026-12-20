
import pytest
from langchain_core.documents import Document

from hamilton_assistant.backends.langchain.document_splitter import (
    LangChainDocumentSplitter,
)


def create_document(content: str) -> Document:
    return Document(
        page_content=content,
        metadata={
            "source_id": "test-source-123",
            "source_url": "https://www.hamilton.ca/example",
            "title": "Example City page",
            "category": "general",
        },
    )


def test_splits_long_document_into_smaller_chunks():
    document = create_document(
        "Hamilton City information. " * 150
    )

    splitter = LangChainDocumentSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )

    chunks = splitter.split_documents([document])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 300 for chunk in chunks)


def test_preserves_source_metadata():
    document = create_document(
        "Waste collection information. " * 50
    )

    splitter = LangChainDocumentSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )

    chunks = splitter.split_documents([document])

    assert chunks

    for chunk in chunks:
        assert chunk.metadata["source_id"] == "test-source-123"
        assert (
            chunk.metadata["source_url"]
            == "https://www.hamilton.ca/example"
        )
        assert chunk.metadata["title"] == "Example City page"
        assert chunk.metadata["category"] == "general"


def test_adds_chunk_index_and_count():
    document = create_document(
        "Hamilton City information. " * 100
    )

    splitter = LangChainDocumentSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )

    chunks = splitter.split_documents([document])

    assert len(chunks) > 1

    for index, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == index
        assert chunk.metadata["chunk_count"] == len(chunks)


def test_adds_start_index_metadata():
    document = create_document(
        "Hamilton City information. " * 100
    )

    splitter = LangChainDocumentSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )

    chunks = splitter.split_documents([document])

    assert all("start_index" in chunk.metadata for chunk in chunks)
    assert chunks[0].metadata["start_index"] == 0


def test_does_not_split_short_document():
    document = create_document(
        "Hamilton City information."
    )

    splitter = LangChainDocumentSplitter()

    chunks = splitter.split_documents([document])

    assert len(chunks) == 1
    assert chunks[0].page_content == document.page_content
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["chunk_count"] == 1


def test_handles_empty_document_list():
    splitter = LangChainDocumentSplitter()

    assert splitter.split_documents([]) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 150),
    ],
)
def test_rejects_invalid_configuration(
    chunk_size: int,
    chunk_overlap: int,
):
    with pytest.raises(ValueError):
        LangChainDocumentSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_splits_all_120_project_documents():
    from hamilton_assistant.backends.langchain.document_loader import (
        CityDocumentLoader,
    )

    documents = CityDocumentLoader().load()

    splitter = LangChainDocumentSplitter()

    chunks = splitter.split_documents(documents)

    assert len(documents) == 120
    assert len(chunks) >= len(documents)

    assert all(chunk.page_content.strip() for chunk in chunks)

    assert all(
        len(chunk.page_content) <= 1200
        for chunk in chunks
    )

    assert all(
        {
            "source_id",
            "source_url",
            "title",
            "category",
            "chunk_index",
            "chunk_count",
            "start_index",
        }.issubset(chunk.metadata)
        for chunk in chunks
    )

    source_ids = {
        document.metadata["source_id"]
        for document in documents
    }

    chunk_source_ids = {
        chunk.metadata["source_id"]
        for chunk in chunks
    }

    assert source_ids == chunk_source_ids
