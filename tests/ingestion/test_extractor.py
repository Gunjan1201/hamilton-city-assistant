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


def test_preserves_heading_hierarchy():
    html = """
    <main>
        <h1>Waste Collection</h1>
        <h2>Garbage</h2>
        <h3>Collection Schedule</h3>
        <p>Garbage is collected weekly.</p>
    </main>
    """

    result = extract_page(html)

    paragraph = next(
        block
        for block in result.blocks
        if block.content == "Garbage is collected weekly."
    )

    assert paragraph.heading_path == (
        "Waste Collection",
        "Garbage",
        "Collection Schedule",
    )


def test_preserves_nested_lists():
    html = """
    <main>
        <h1>Garbage</h1>
        <ul>
            <li>Place items outside.
                <ul>
                    <li>Keep the area clear.</li>
                </ul>
            </li>
        </ul>
    </main>
    """

    result = extract_page(html)

    list_block = next(block for block in result.blocks if block.block_type == "list")

    assert "Place items outside." in list_block.content
    assert "Keep the area clear." in list_block.content
    assert "  - Keep the area clear." in list_block.content


def test_preserves_table_headers_and_rows():
    html = """
    <main>
        <h1>Water Rates</h1>
        <table>
            <tr><th>Service</th><th>Rate</th></tr>
            <tr><td>Water</td><td>$2.00</td></tr>
        </table>
    </main>
    """

    result = extract_page(html)

    table = next(block for block in result.blocks if block.block_type == "table")

    assert "Service: Water" in table.content
    assert "Rate: $2.00" in table.content


def test_preserves_accordion_title_and_answer():
    html = """
    <main>
        <h1>Utilities Billing</h1>
        <div class="accordion-item">
            <button class="accordion-item--toggle">
                How can I pay my bill?
            </button>
            <div class="accordion-item--content">
                <p>You can pay online or at a bank.</p>
            </div>
        </div>
    </main>
    """

    result = extract_page(html)

    title = next(
        block for block in result.blocks if block.block_type == "accordion_title"
    )

    answer = next(
        block
        for block in result.blocks
        if block.content == "You can pay online or at a bank."
    )

    assert title.content == "How can I pay my bill?"
    assert title.metadata["accordion_id"] == answer.metadata["accordion_id"]


def test_preserves_listing_records():
    html = """
    <main>
        <h1>Election Results</h1>
        <h2>Ward 1</h2>
        <div class="block-content--type-text-listing-item">
            <div class="block-content__content">
                <h4>Polling Location 101</h4>
                <p>Candidate A - 100 Candidate B - 90</p>
            </div>
        </div>
    </main>
    """

    result = extract_page(html)

    record = next(block for block in result.blocks if block.block_type == "record")

    assert record.heading_path == ("Election Results", "Ward 1")
    assert "Polling Location 101" in record.content
    assert "Candidate A - 100" in record.content
