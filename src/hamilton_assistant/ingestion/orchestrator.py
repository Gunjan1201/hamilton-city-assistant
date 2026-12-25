from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from hamilton_assistant.ingestion.chunk_repository import ChunkRepository
from hamilton_assistant.ingestion.chunker import (
    DocumentChunk,
    chunk_blocks,
    chunk_text,
)
from hamilton_assistant.ingestion.extractor import (
    ContentBlock,
    ExtractedPage,
    extract_page,
)
from hamilton_assistant.ingestion.fetcher import CityPageFetcher
from hamilton_assistant.ingestion.hashing import (
    calculate_content_hash,
    normalize_content,
)
from hamilton_assistant.ingestion.repository import SourceDocumentRepository
from hamilton_assistant.ingestion.storage import DocumentFileStorage

IngestionOutcome = Literal[
    "created",
    "updated",
    "unchanged",
    "not_modified",
]


@dataclass(frozen=True)
class IngestionResult:
    source_url: str
    outcome: IngestionOutcome
    content_hash: str | None
    document_id: int | None


class DocumentIngestionService:
    """Coordinates fetching, extracting, chunking, and storing City pages."""

    def __init__(
        self,
        *,
        fetcher: CityPageFetcher | None = None,
        extractor: Callable[[str], ExtractedPage] = extract_page,
        storage: DocumentFileStorage | None = None,
        repository: SourceDocumentRepository | None = None,
        chunk_repository: ChunkRepository | None = None,
        chunker: Callable[[str], list[DocumentChunk]] = chunk_text,
        structured_chunker: Callable[
            [Sequence[ContentBlock]], list[DocumentChunk]
        ] = chunk_blocks,
    ) -> None:
        self.fetcher = fetcher or CityPageFetcher()
        self.extractor = extractor
        self.storage = storage or DocumentFileStorage()
        self.repository = repository or SourceDocumentRepository()
        self.chunk_repository = chunk_repository or ChunkRepository()
        self.chunker = chunker
        self.structured_chunker = structured_chunker

    def _chunk_page(
        self,
        page: ExtractedPage,
        content: str,
    ) -> list[DocumentChunk]:
        """Use structured blocks when available, otherwise use flat text."""
        if page.blocks:
            return self.structured_chunker(page.blocks)

        return self.chunker(content)

    def _backfill_chunks(
        self,
        document_id: int,
        page: ExtractedPage,
        content: str,
    ) -> None:
        """Create missing chunks using freshly extracted page content."""
        chunks = self._chunk_page(page, content)

        if not chunks:
            raise ValueError(f"Document {document_id} has no usable content to chunk.")

        self.chunk_repository.replace_chunks(document_id, chunks)

    def _extract_stored_page(
        self,
        source_url: str,
    ) -> tuple[ExtractedPage, str]:
        """Re-extract a page from its locally stored original HTML."""
        raw_html = self.storage.read_raw_html(source_url)
        page = self.extractor(raw_html)
        content = normalize_content(page.content)

        if not content:
            raise ValueError(
                f"No usable content was extracted from stored HTML: {source_url}"
            )

        return page, content

    def ingest(
        self,
        source_url: str,
        *,
        source_metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Fetch and persist one approved City of Hamilton page."""

        if source_metadata is not None and not isinstance(source_metadata, dict):
            raise TypeError("Source metadata must be a dictionary.")

        inventory_metadata = source_metadata or {}

        existing = self.repository.get_existing(source_url)

        fetch_result = self.fetcher.fetch(
            source_url,
            etag=existing.etag if existing else None,
            last_modified=existing.last_modified if existing else None,
        )

        # Handle HTTP 304 independently. A not-modified response has no HTML.
        if fetch_result.not_modified:
            if inventory_metadata:
                self.repository.update_source_metadata(
                    source_url,
                    inventory_metadata,
                )

            self.repository.mark_not_modified(
                source_url,
                etag=fetch_result.etag,
                last_modified=fetch_result.last_modified,
            )

            # Backfill missing chunks from previously stored HTML if needed.
            # Backfill missing chunks from previously stored HTML if needed.
            if (
                existing is not None
                and existing.id is not None
                and self.chunk_repository.count_chunks(existing.id) == 0
            ):
                page, content = self._extract_stored_page(source_url)
                self._backfill_chunks(existing.id, page, content)

            return IngestionResult(
                source_url=source_url,
                outcome="not_modified",
                content_hash=existing.content_hash if existing else None,
                document_id=None,
            )

        # A successful non-304 response must contain HTML.
        if fetch_result.html is None:
            raise ValueError(
                "The fetcher returned a successful response without HTML content."
            )

        page = self.extractor(fetch_result.html)
        content = normalize_content(page.content)

        if not content:
            raise ValueError(f"No usable content was extracted from {source_url}")

        content_hash = calculate_content_hash(content)

        stored_files = self.storage.store(
            source_url=source_url,
            raw_html=fetch_result.html,
            processed_content=content,
        )

        combined_metadata = dict(page.metadata or {})
        combined_metadata.update(inventory_metadata)

        document_id = self.repository.save_document(
            source_url=source_url,
            title=page.title,
            content=content,
            content_hash=content_hash,
            content_type=fetch_result.content_type,
            etag=fetch_result.etag,
            last_modified=fetch_result.last_modified,
            raw_file_path=str(stored_files.raw_file_path),
            processed_file_path=str(stored_files.processed_file_path),
            source_metadata=combined_metadata,
        )

        if existing is None:
            outcome: IngestionOutcome = "created"
        elif existing.content_hash == content_hash:
            outcome = "unchanged"
        else:
            outcome = "updated"

        if outcome in ("created", "updated"):
            chunks = self._chunk_page(page, content)
            self.chunk_repository.replace_chunks(document_id, chunks)

        elif self.chunk_repository.count_chunks(document_id) == 0:
            self._backfill_chunks(document_id, page, content)

        return IngestionResult(
            source_url=source_url,
            outcome=outcome,
            content_hash=content_hash,
            document_id=document_id,
        )
