
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class LangChainDocumentSplitter:
    """Split City of Hamilton documents using LangChain."""

    def __init__(
        self,
        *,
        chunk_size: int = 1200,
        chunk_overlap: int = 150,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ],
        )

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """Split documents and preserve their source metadata."""

        chunks: list[Document] = []

        for document in documents:
            split_documents = self.splitter.split_documents(
                [document]
            )

            total_chunks = len(split_documents)

            for chunk_index, chunk in enumerate(split_documents):
                chunk.metadata = {
                    **chunk.metadata,
                    "chunk_index": chunk_index,
                    "chunk_count": total_chunks,
                }

                chunks.append(chunk)

        return chunks
