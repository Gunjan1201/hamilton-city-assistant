
import httpx
import pytest

from hamilton_assistant.ingestion.fetcher import (
    CityPageFetcher,
    FetchError,
)


CITY_URL = "https://www.hamilton.ca/test-page"
HTML = "<html><body><h1>City of Hamilton</h1></body></html>"


def make_fetcher(handler, **kwargs):
    transport = httpx.MockTransport(handler)
    return CityPageFetcher(transport=transport, **kwargs)


def test_fetches_html_successfully():
    def handler(request):
        assert request.url.host == "www.hamilton.ca"
        return httpx.Response(
            200,
            headers={
                "Content-Type": "text/html; charset=utf-8",
                "ETag": '"version-1"',
                "Last-Modified": "Fri, 18 Dec 2026 12:00:00 GMT",
            },
            text=HTML,
        )

    result = make_fetcher(handler).fetch(CITY_URL)

    assert result.status_code == 200
    assert result.html == HTML
    assert result.content_type == "text/html"
    assert result.etag == '"version-1"'
    assert result.last_modified is not None
    assert result.not_modified is False


def test_sends_conditional_request_headers():
    def handler(request):
        assert request.headers["If-None-Match"] == '"version-1"'
        assert request.headers["If-Modified-Since"] == "yesterday"
        return httpx.Response(304)

    result = make_fetcher(handler).fetch(
        CITY_URL,
        etag='"version-1"',
        last_modified="yesterday",
    )

    assert result.not_modified is True
    assert result.html is None


def test_rejects_non_html_content():
    def handler(request):
        return httpx.Response(
            200,
            headers={"Content-Type": "application/pdf"},
            content=b"not html",
        )

    with pytest.raises(FetchError, match="Unsupported content type"):
        make_fetcher(handler).fetch(CITY_URL)


def test_rejects_response_exceeding_size_limit():
    def handler(request):
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"x" * 100,
        )

    fetcher = make_fetcher(handler, max_response_bytes=50)

    with pytest.raises(FetchError, match="maximum allowed size"):
        fetcher.fetch(CITY_URL)


def test_rejects_oversized_content_length():
    def handler(request):
        return httpx.Response(
            200,
            headers={
                "Content-Type": "text/html",
                "Content-Length": "1000",
            },
            content=b"x",
        )

    fetcher = make_fetcher(handler, max_response_bytes=50)

    with pytest.raises(FetchError, match="maximum allowed size"):
        fetcher.fetch(CITY_URL)


def test_follows_approved_redirect():
    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(
                302,
                headers={"Location": "/new"},
            )

        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text=HTML,
        )

    result = make_fetcher(handler).fetch(
        "https://www.hamilton.ca/old"
    )

    assert result.status_code == 200
    assert result.url == "https://www.hamilton.ca/new"


def test_rejects_redirect_to_unapproved_domain():
    def handler(request):
        return httpx.Response(
            302,
            headers={"Location": "https://example.com/"},
        )

    with pytest.raises(FetchError, match="not an approved City URL"):
        make_fetcher(handler).fetch(CITY_URL)


def test_rejects_too_many_redirects():
    def handler(request):
        return httpx.Response(
            302,
            headers={"Location": "/another-page"},
        )

    fetcher = make_fetcher(handler, max_redirects=2)

    with pytest.raises(FetchError, match="Maximum redirect count"):
        fetcher.fetch(CITY_URL)


def test_rejects_unapproved_initial_url():
    def handler(request):
        pytest.fail("HTTP request should not have been made.")

    with pytest.raises(ValueError):
        make_fetcher(handler).fetch("https://example.com/")


def test_rejects_http_server_error():
    def handler(request):
        return httpx.Response(503)

    with pytest.raises(httpx.HTTPStatusError):
        make_fetcher(handler).fetch(CITY_URL)


def test_rejects_invalid_utf8():
    def handler(request):
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=b"\xff\xfe\xfa",
        )

    with pytest.raises(FetchError, match="decoded as UTF-8"):
        make_fetcher(handler).fetch(CITY_URL)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        CityPageFetcher(timeout=0)

    with pytest.raises(ValueError):
        CityPageFetcher(max_response_bytes=0)

    with pytest.raises(ValueError):
        CityPageFetcher(max_redirects=-1)
