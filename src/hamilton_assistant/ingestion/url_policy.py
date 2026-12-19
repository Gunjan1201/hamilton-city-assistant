
from urllib.parse import urlsplit, urlunsplit


ALLOWED_HOSTS = {
    "hamilton.ca",
    "www.hamilton.ca",
}

MAX_URL_LENGTH = 2048


class InvalidSourceURL(ValueError):
    """Raised when a URL is not an approved City of Hamilton source."""


def validate_city_url(url: str) -> str:
    """
    Validate and normalize an official City of Hamilton HTTPS URL.

    Only the exact approved hostnames are accepted.
    URL fragments are removed because they are not sent to the server.
    """
    if not isinstance(url, str) or not url:
        raise InvalidSourceURL("URL must be a non-empty string.")

    if len(url) > MAX_URL_LENGTH:
        raise InvalidSourceURL("URL exceeds the maximum allowed length.")

    if url != url.strip():
        raise InvalidSourceURL("URL must not contain surrounding whitespace.")

    if any(ord(character) < 32 for character in url):
        raise InvalidSourceURL("URL contains invalid control characters.")

    if "\\" in url:
        raise InvalidSourceURL("Backslashes are not allowed in URLs.")

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise InvalidSourceURL("URL is malformed.") from exc

    if parsed.scheme.lower() != "https":
        raise InvalidSourceURL("Only HTTPS URLs are allowed.")

    if not hostname:
        raise InvalidSourceURL("URL must contain a hostname.")

    hostname = hostname.lower().rstrip(".")

    if hostname not in ALLOWED_HOSTS:
        raise InvalidSourceURL(
            f"Hostname is not an approved City of Hamilton domain: {hostname}"
        )

    if parsed.username is not None or parsed.password is not None:
        raise InvalidSourceURL("URLs containing credentials are not allowed.")

    if port is not None and port != 443:
        raise InvalidSourceURL("Only the standard HTTPS port is allowed.")

    return urlunsplit(
        (
            "https",
            hostname,
            parsed.path or "/",
            parsed.query,
            "",
        )
    )
