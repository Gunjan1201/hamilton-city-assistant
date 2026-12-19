
import pytest

from hamilton_assistant.ingestion.url_policy import (
    InvalidSourceURL,
    validate_city_url,
)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "https://www.hamilton.ca/",
            "https://www.hamilton.ca/",
        ),
        (
            "https://hamilton.ca/city-services",
            "https://hamilton.ca/city-services",
        ),
        (
            "https://www.hamilton.ca/city-services?category=waste",
            "https://www.hamilton.ca/city-services?category=waste",
        ),
        (
            "https://www.hamilton.ca/city-services#section",
            "https://www.hamilton.ca/city-services",
        ),
        (
            "https://www.hamilton.ca:443/city-services",
            "https://www.hamilton.ca/city-services",
        ),
    ],
)
def test_accepts_approved_city_urls(url, expected):
    assert validate_city_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://www.hamilton.ca/",
        "https://hamilton.ca.example.com/",
        "https://fakehamilton.ca/",
        "https://subdomain.hamilton.ca/",
        "https://google.com/",
        "https://www.hamilton.ca:8080/",
        "https://user:password@www.hamilton.ca/",
        "https://www.hamilton.ca.evil.com/",
        "https://www.hamilton.ca\\@evil.com/",
        " https://www.hamilton.ca/",
        "https://www.hamilton.ca:invalid/",
    ],
)
def test_rejects_unapproved_or_malformed_urls(url):
    with pytest.raises(InvalidSourceURL):
        validate_city_url(url)


def test_rejects_non_string_input():
    with pytest.raises(InvalidSourceURL):
        validate_city_url(None)
