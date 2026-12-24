import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from hamilton_assistant.ingestion.url_policy import validate_city_url


class StorageError(RuntimeError):
    """Raised when ingestion files cannot be stored or read safely."""


@dataclass(frozen=True)
class StoredFiles:
    """Paths to the stored raw and processed webpage content."""

    raw_file_path: Path
    processed_file_path: Path


class DocumentFileStorage:
    """Store and retrieve raw HTML and processed text for City webpages."""

    def __init__(self, base_dir: Path | str = ".") -> None:
        self.base_dir = Path(base_dir)
        self.raw_dir = self.base_dir / "data" / "raw"
        self.processed_dir = self.base_dir / "data" / "processed"

    @staticmethod
    def _source_id(source_url: str) -> str:
        """Generate a deterministic identifier from a validated URL."""
        normalized_url = validate_city_url(source_url)
        return hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()

    @staticmethod
    def _write_atomic(path: Path, content: str) -> None:
        """Write UTF-8 text atomically within the destination directory."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, path)

        except OSError as exc:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

            raise StorageError(f"Could not write ingestion file: {path}") from exc

    def read_raw_html(self, source_url: str) -> str:
        """Read previously stored raw HTML for an approved City URL."""
        source_id = self._source_id(source_url)
        raw_path = self.raw_dir / f"{source_id}.html"

        try:
            content = raw_path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise StorageError(
                f"Raw HTML file does not exist for source: {source_url}"
            ) from exc
        except OSError as exc:
            raise StorageError(f"Could not read raw HTML file: {raw_path}") from exc

        if not content.strip():
            raise StorageError(f"Raw HTML file is empty for source: {source_url}")

        return content

    def store(
        self,
        source_url: str,
        raw_html: str,
        processed_content: str,
    ) -> StoredFiles:
        """Store the original HTML and processed webpage text."""
        if not isinstance(raw_html, str) or not raw_html.strip():
            raise StorageError("Raw HTML must not be empty.")

        if not isinstance(processed_content, str) or not processed_content.strip():
            raise StorageError("Processed content must not be empty.")

        source_id = self._source_id(source_url)

        raw_path = self.raw_dir / f"{source_id}.html"
        processed_path = self.processed_dir / f"{source_id}.txt"

        self._write_atomic(raw_path, raw_html)
        self._write_atomic(processed_path, processed_content)

        return StoredFiles(
            raw_file_path=raw_path,
            processed_file_path=processed_path,
        )
