
import math
import uuid
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine, PGVectorStore


DEFAULT_LANGCHAIN_TABLE = "langchain_city_chunks"
DEFAULT_VECTOR_DIMENSIONS = 1536

# A fixed namespace makes chunk IDs deterministic across ingestion runs.
CHUNK_ID_NAMESPACE = uuid.UUID(
    "c7c58a92-9d0d-4c6c-9b1a-4f6b30bba902"
)


class LangChainVectorStoreError(RuntimeError):
    """Raised when the LangChain vector store cannot operate safely."""


class LangChainCityVectorStore:
    """Isolated LangChain vector store for City of Hamilton content."""

    def __init__(
        self,
        *,
        engine: PGEngine,
        vector_store: PGVectorStore,
        table_name: str = DEFAULT_LANGCHAIN_TABLE,
    ) -> None:
        self.engine = engine
        self.vector_store = vector_store
        self.table_name = table_name

    @staticmethod
    def initialize_table(
        engine: PGEngine,
        *,
        table_name: str = DEFAULT_LANGCHAIN_TABLE,
        vector_dimensions: int = DEFAULT_VECTOR_DIMENSIONS,
    ) -> None:
        """Create the experimental vector table without overwriting it."""

        if not isinstance(table_name, str) or not table_name.strip():
            raise ValueError("Table name cannot be empty.")

        if (
            not isinstance(vector_dimensions, int)
            or isinstance(vector_dimensions, bool)
            or vector_dimensions < 1
        ):
            raise ValueError("Vector dimensions must be a positive integer.")

        engine.init_vectorstore_table(
            table_name=table_name,
            vector_size=vector_dimensions,
            schema_name="public",
            content_column="content",
            embedding_column="embedding",
            id_column="langchain_id",
            metadata_json_column="langchain_metadata",
            store_metadata=True,
            overwrite_existing=False,
        )

    @classmethod
    def connect(
        cls,
        *,
        engine: PGEngine,
        embedding_service: Embeddings,
        table_name: str = DEFAULT_LANGCHAIN_TABLE,
        k: int = 4,
    ) -> "LangChainCityVectorStore":
        """Connect to an already initialized experimental vector table."""

        if not isinstance(table_name, str) or not table_name.strip():
            raise ValueError("Table name cannot be empty.")

        if (
            not isinstance(k, int)
            or isinstance(k, bool)
            or k < 1
        ):
            raise ValueError("k must be a positive integer.")

        vector_store = PGVectorStore.create_sync(
            engine=engine,
            embedding_service=embedding_service,
            table_name=table_name,
            schema_name="public",
            content_column="content",
            embedding_column="embedding",
            id_column="langchain_id",
            metadata_json_column="langchain_metadata",
            k=k,
        )

        return cls(
            engine=engine,
            vector_store=vector_store,
            table_name=table_name,
        )

    @staticmethod
    def _chunk_id(document: Document) -> str:
        """Generate a stable UUID from source identity and chunk position."""

        source_id = document.metadata.get("source_id")
        chunk_index = document.metadata.get("chunk_index")

        if not isinstance(source_id, str) or not source_id.strip():
            raise LangChainVectorStoreError(
                "Every chunk must contain a valid source_id."
            )

        if (
            not isinstance(chunk_index, int)
            or isinstance(chunk_index, bool)
            or chunk_index < 0
        ):
            raise LangChainVectorStoreError(
                "Every chunk must contain a non-negative chunk_index."
            )

        identity = f"{source_id}:{chunk_index}"

        return str(uuid.uuid5(CHUNK_ID_NAMESPACE, identity))

    def add_documents(
        self,
        documents: Sequence[Document],
    ) -> list[str]:
        """Insert or update chunks using deterministic document IDs."""

        if not documents:
            return []

        document_list = list(documents)
        ids = [
            self._chunk_id(document)
            for document in document_list
        ]

        if len(ids) != len(set(ids)):
            raise LangChainVectorStoreError(
                "Duplicate source and chunk identities were provided."
            )

        for document in document_list:
            if not document.page_content.strip():
                raise LangChainVectorStoreError(
                    "Cannot store an empty document."
                )

        return self.vector_store.add_documents(
            documents=document_list,
            ids=ids,
        )

    def similarity_search(
        self,
        query: str,
        *,
        k: int = 4,
        filter: dict | None = None,
    ) -> list[Document]:
        """Retrieve the most similar chunks using query text."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        self._validate_k(k)

        return self.vector_store.similarity_search(
            query=query,
            k=k,
            filter=filter,
        )

    def similarity_search_by_vector(
        self,
        query_vector: list[float],
        *,
        k: int = 4,
        filter: dict | None = None,
    ) -> list[Document]:
        """Retrieve chunks using an existing embedding vector."""

        self._validate_k(k)
        self._validate_query_vector(query_vector)

        return self.vector_store.similarity_search_by_vector(
            embedding=query_vector,
            k=k,
            filter=filter,
        )

    @staticmethod
    def _validate_k(k: int) -> None:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer.")

    @staticmethod
    def _validate_query_vector(query_vector: list[float]) -> None:
        if not isinstance(query_vector, list):
            raise TypeError("Query vector must be a list.")

        if len(query_vector) != DEFAULT_VECTOR_DIMENSIONS:
            raise ValueError(
                f"Query vector must contain exactly "
                f"{DEFAULT_VECTOR_DIMENSIONS} values."
            )

        for value in query_vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("Every query vector value must be numeric.")

            if not math.isfinite(value):
                raise ValueError("Query vector values must be finite.")
