import pytest

from hamilton_assistant.ingestion.extractor import (
    ExtractionError,
    extract_page,
)


def test_extracts_title_and_main_content():
    html = """
    <html>
      <head>
        <title>Waste Collection</title>
      </head>
      <body>
        <nav>Home Services Contact</nav>
        <main>
          <h1>Waste Collection</h1>
          <p>Find your waste collection schedule.</p>
          <p>Set out your bins by 7 AM.</p>
        </main>
        <footer>Copyright City of Hamilton</footer>
      </body>
    </html>
    """

    result = extract_page(html)

    assert result.title == "Waste Collection"
    assert "Find your waste collection schedule." in result.content
    assert "Set out your bins by 7 AM." in result.content
    assert "Home Services Contact" not in result.content
    assert "Copyright City of Hamilton" not in result.content


def test_prefers_main_over_other_page_content():
    html = """
    <html>
      <body>
        <div>Unrelated promotional content</div>
        <main>
          <h1>Parking</h1>
          <p>Learn about parking permits.</p>
        </main>
      </body>
    </html>
    """

    result = extract_page(html)

    assert result.title == "Parking"
    assert "Learn about parking permits." in result.content
    assert "Unrelated promotional content" not in result.content


def test_supports_article_content():
    html = """
    <html>
      <body>
        <article>
          <h1>Recycling</h1>
          <p>Recycling information for residents.</p>
        </article>
      </body>
    </html>
    """

    result = extract_page(html)

    assert result.title == "Recycling"
    assert "Recycling information for residents." in result.content


def test_extracts_meta_description():
    html = """
    <html>
      <head>
        <meta name="description"
              content="Official information about city services.">
      </head>
      <body>
        <main>
          <h1>City Services</h1>
          <p>Information for residents.</p>
        </main>
      </body>
    </html>
    """

    result = extract_page(html)

    assert result.metadata["description"] == (
        "Official information about city services."
    )


def test_removes_scripts_styles_and_hidden_content():
    html = """
    <html>
      <body>
        <main>
          <h1>Public Transit</h1>
          <p>Transit information for residents.</p>
          <script>secretScriptData()</script>
          <style>.hidden { display: none; }</style>
          <div hidden>Hidden content</div>
          <div aria-hidden="true">Invisible content</div>
        </main>
      </body>
    </html>
    """

    result = extract_page(html)

    assert "Transit information for residents." in result.content
    assert "secretScriptData" not in result.content
    assert "display: none" not in result.content
    assert "Hidden content" not in result.content
    assert "Invisible content" not in result.content


def test_falls_back_to_body_when_no_main_or_article_exists():
    html = """
    <html>
      <head><title>City News</title></head>
      <body>
        <h1>City News</h1>
        <p>Latest updates from the City.</p>
      </body>
    </html>
    """

    result = extract_page(html)

    assert result.title == "City News"
    assert "Latest updates from the City." in result.content


def test_uses_fallback_title_when_no_title_exists():
    html = """
    <html>
      <body>
        <main>
          <p>Information for residents.</p>
        </main>
      </body>
    </html>
    """

    result = extract_page(html)

    assert result.title == "Untitled City webpage"


def test_normalizes_whitespace():
    html = """
    <main>
      <h1>Waste Services</h1>
      <p>
        Collection
        schedules     and
        services.
      </p>
    </main>
    """

    result = extract_page(html)

    assert "Collection schedules and services." in result.content


@pytest.mark.parametrize("html", ["", "   ", "<html><body></body></html>"])
def test_rejects_empty_or_contentless_html(html):
    with pytest.raises(ExtractionError):
        extract_page(html)


def test_rejects_non_string_input():
    with pytest.raises(ExtractionError):
        extract_page(None)


def test_extract_page_removes_hamilton_alerts_and_sidebar_navigation():
    html = """
    <html>
        <head><title>Garbage & Recycling</title></head>
        <body>
            <div class="alert-message">
                Happy Holidays: What's Open & Closed
            </div>

            <nav id="block-main-navigation">
                Home & Neighbourhood
            </nav>

            <div class="block-sidebar-menu">
                Apartment Waste
            </div>

            <main>
                <h1>Garbage & Recycling</h1>
                <p>
                    Learn about the City's waste management programs.
                </p>
                <p>
                    Find your collection schedule.
                </p>
            </main>
        </body>
    </html>
    """

    result = extract_page(html)

    assert result.title == "Garbage & Recycling"
    assert "waste management programs" in result.content
    assert "collection schedule" in result.content

    assert "Happy Holidays" not in result.content
    assert "Home & Neighbourhood" not in result.content
    assert "Apartment Waste" not in result.content


def test_extract_page_preserves_useful_content_blocks():
    html = """
    <html>
        <body>
            <main>
                <h1>Green Bin & Composting</h1>

                <div class="image-cta-inline-block">
                    <p>
                        Backyard composting reduces household waste.
                    </p>
                </div>

                <section>
                    <h2>Green Bin Tips</h2>
                    <p>Keep your green bin clean and securely stored.</p>
                </section>
            </main>
        </body>
    </html>
    """

    result = extract_page(html)

    assert "Backyard composting reduces household waste." in result.content
    assert "Green Bin Tips" in result.content
    assert "Keep your green bin clean" in result.content


def test_extract_page_preserves_nested_heading_hierarchy():
    html = """
    <html>
        <body>
            <main>
                <h1>Waste Collection</h1>
                <p>Information about city waste services.</p>

                <h2>Garbage</h2>
                <p>Garbage collection happens weekly.</p>

                <h3>Collection Schedule</h3>
                <p>Check your collection day online.</p>

                <h2>Recycling</h2>
                <p>Recycling collection happens every two weeks.</p>
            </main>
        </body>
    </html>
    """

    result = extract_page(html)

    assert "# Waste Collection" in result.content
    assert "## Garbage" in result.content
    assert "### Collection Schedule" in result.content
    assert "## Recycling" in result.content

    assert result.content.index("# Waste Collection") < (
        result.content.index("## Garbage")
    )
    assert result.content.index("## Garbage") < (
        result.content.index("### Collection Schedule")
    )
    assert result.content.index("### Collection Schedule") < (
        result.content.index("## Recycling")
    )
