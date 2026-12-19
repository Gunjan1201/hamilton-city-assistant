from dataclasses import dataclass
from urllib.parse import urljoin

import httpx

from hamilton_assistant.ingestion.url_policy import (
    InvalidSourceURL,
    validate_city_url,
)

MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_REDIRECTS = 5

REDIRECT_STATUSES = {301, 302, 303, 307, 308}
ALLOWED_CONTENT_TYPES = {
    "text/html",
    "application/xhtml+xml",
}


class FetchError(RuntimeError):
    """Raised when a City webpage cannot be safely fetched."""


@dataclass(frozen=True)
class FetchResult:
    status_code: int
    url: str
    html: str | None
    content_type: str | None
    etag: str | None
    last_modified: str | None

    @property
    def not_modified(self) -> bool:
        return self.status_code == 304


class CityPageFetcher:
    """Fetch approved City of Hamilton webpages safely."""

    def __init__(
        self,
        *,
        timeout: float = 15.0,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        max_redirects: int = MAX_REDIRECTS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero.")

        if max_response_bytes <= 0:
            raise ValueError("Maximum response size must be positive.")

        if max_redirects < 0:
            raise ValueError("Maximum redirects cannot be negative.")

        self.timeout = httpx.Timeout(
            connect=5.0,
            read=timeout,
            write=5.0,
            pool=5.0,
        )
        self.max_response_bytes = max_response_bytes
        self.max_redirects = max_redirects
        self.transport = transport

    def fetch(
        self,
        url: str,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> FetchResult:
        current_url = validate_city_url(url)

        headers = {
            "User-Agent": "HamiltonCityAssistantBot/1.0",
            "Accept": "text/html,application/xhtml+xml",
        }

        if etag:
            headers["If-None-Match"] = etag

        if last_modified:
            headers["If-Modified-Since"] = last_modified

        with httpx.Client(
            timeout=self.timeout,
            follow_redirects=False,
            transport=self.transport,
        ) as client:
            for redirect_count in range(self.max_redirects + 1):
                with client.stream(
                    "GET",
                    current_url,
                    headers=headers,
                ) as response:
                    if response.status_code in REDIRECT_STATUSES:
                        if redirect_count >= self.max_redirects:
                            raise FetchError("Maximum redirect count exceeded.")

                        location = response.headers.get("location")
                        if not location:
                            raise FetchError(
                                "Redirect response did not include a Location header."
                            )

                        next_url = urljoin(current_url, location)

                        try:
                            current_url = validate_city_url(next_url)
                        except InvalidSourceURL as exc:
                            raise FetchError(
                                "Redirect destination is not an approved City URL."
                            ) from exc

                        continue

                    if response.status_code == 304:
                        return FetchResult(
                            status_code=304,
                            url=current_url,
                            html=None,
                            content_type=response.headers.get("content-type"),
                            etag=response.headers.get("etag"),
                            last_modified=response.headers.get("last-modified"),
                        )

                    response.raise_for_status()

                    content_type = (
                        response.headers.get("content-type", "")
                        .split(";", maxsplit=1)[0]
                        .strip()
                        .lower()
                    )

                    if content_type not in ALLOWED_CONTENT_TYPES:
                        raise FetchError(
                            f"Unsupported content type: {content_type or 'missing'}"
                        )

                    content_length = response.headers.get("content-length")

                    if content_length:
                        try:
                            declared_size = int(content_length)
                        except ValueError as exc:
                            raise FetchError(
                                "Invalid Content-Length response header."
                            ) from exc

                        if declared_size < 0:
                            raise FetchError("Invalid negative Content-Length.")

                        if declared_size > self.max_response_bytes:
                            raise FetchError(
                                "Response exceeds the maximum allowed size."
                            )

                    body = bytearray()

                    for chunk in response.iter_bytes():
                        body.extend(chunk)

                        if len(body) > self.max_response_bytes:
                            raise FetchError(
                                "Response exceeds the maximum allowed size."
                            )

                    try:
                        html = bytes(body).decode("utf-8-sig")
                    except UnicodeDecodeError as exc:
                        raise FetchError(
                            "Response could not be decoded as UTF-8."
                        ) from exc

                    return FetchResult(
                        status_code=response.status_code,
                        url=current_url,
                        html=html,
                        content_type=content_type,
                        etag=response.headers.get("etag"),
                        last_modified=response.headers.get("last-modified"),
                    )

        raise FetchError("Unable to fetch the requested City webpage.")
