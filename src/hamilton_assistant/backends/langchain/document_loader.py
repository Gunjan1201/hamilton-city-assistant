
import hashlib
import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from hamilton_assistant.ingestion.url_policy import (
    InvalidSourceURL,
    validate_city_url,
)


class LangChainDocumentLoaderError(RuntimeError):
    """Raised when the local City document corpus cannot be loaded safely."""


class CityDocumentLoader:
    """Load approved local City of Hamilton content as LangChain documents."""

    def __init__(
        self,
        *,
        project_root: Path | str = ".",
        inventory_path: Path | str | None = None,
        processed_dir: Path | str | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()

        self.inventory_path = (
            Path(inventory_path)
            if inventory_path is not None
            else self.project_root / "config" / "ingestion_sources.json"
        )

        self.processed_dir = (
            Path(processed_dir)
            if processed_dir is not None
            else self.project_root / "data" / "processed"
        )

    @staticmethod
    def _source_id(source_url: str) -> str:
        normalized_url = validate_city_url(source_url)

        return hashlib.sha256(
            normalized_url.encode("utf-8")
        ).hexdigest()

    def _read_inventory(self) -> list[dict[str, Any]]:
        try:
            inventory = json.loads(
                self.inventory_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise LangChainDocumentLoaderError(
                f"Could not read source inventory: {self.inventory_path}"
            ) from exc

        if not isinstance(inventory, dict):
            raise LangChainDocumentLoaderError(
                "Source inventory must be a JSON object."
            )

        sources = inventory.get("sources")

        if not isinstance(sources, list):
            raise LangChainDocumentLoaderError(
                "Source inventory must contain a sources list."
            )

        return sources

    def load(self) -> list[Document]:
        """Load every enabled inventory source from local processed files."""

        sources = self._read_inventory()

        documents: list[Document] = []
        expected_files: set[str] = set()

        for source in sources:
            if not isinstance(source, dict):
                raise LangChainDocumentLoaderError(
                    "Every inventory source must be an object."
                )

            if not source.get("enabled", True):
                continue

            source_url = source.get("url")
            title = source.get("title")
            category = source.get("category")

            if not all(
                isinstance(value, str) and value.strip()
                for value in (source_url, title, category)
            ):
                raise LangChainDocumentLoaderError(
                    "Enabled sources require a URL, title, and category."
                )

            try:
                normalized_url = validate_city_url(source_url)
            except InvalidSourceURL as exc:
                raise LangChainDocumentLoaderError(
                    f"Invalid inventory source URL: {source_url}"
                ) from exc

            source_id = self._source_id(normalized_url)
            filename = f"{source_id}.txt"

            if filename in expected_files:
                raise LangChainDocumentLoaderError(
                    f"Duplicate source URL in inventory: {normalized_url}"
                )

            expected_files.add(filename)
            file_path = self.processed_dir / filename

            try:
                content = file_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise LangChainDocumentLoaderError(
                    f"Processed source file is missing or unreadable: {filename}"
                ) from exc

            if not content.strip():
                raise LangChainDocumentLoaderError(
                    f"Processed source file is empty: {filename}"
                )

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source_id": source_id,
                        "source_url": normalized_url,
                        "title": title.strip(),
                        "category": category.strip(),
                    },
                )
            )

        actual_files = {
            path.name
            for path in self.processed_dir.glob("*.txt")
            if path.is_file()
        }

        missing_files = expected_files - actual_files
        unmatched_files = actual_files - expected_files

        if missing_files or unmatched_files:
            raise LangChainDocumentLoaderError(
                "Processed corpus does not match the source inventory. "
                f"Missing: {len(missing_files)}; "
                f"unmatched: {len(unmatched_files)}."
            )

        return documents
