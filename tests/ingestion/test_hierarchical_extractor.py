import pytest

from hamilton_assistant.ingestion.hierarchical_extractor import (
    extract_hierarchical_page,
)
from hamilton_assistant.ingestion.hierarchical_models import (
    HierarchicalExtractionError,
)


def test_extracts_heading_hierarchy_and_content():
    html = """
    <html>
      <body>
        <main>
          <h1>Waste Collection</h1>
          <h2>Garbage</h2>
          <p>Garbage is collected weekly.</p>
          <h3>Collection schedule</h3>
          <p>Check your collection day.</p>
          <h2>Recycling</h2>
          <p>Recycling is collected separately.</p>
        </main>
      </body>
    </html>
    """

    document = extract_hierarchical_page(html)

    assert document.title == "Waste Collection"
    assert len(document.sections) == 3

    assert document.sections[0].heading == "Garbage"
    assert document.sections[0].heading_path == (
        "Waste Collection",
        "Garbage",
    )
    assert "Garbage is collected weekly." in document.sections[0].content

    assert document.sections[1].heading == "Collection schedule"
    assert document.sections[1].heading_path == (
        "Waste Collection",
        "Garbage",
        "Collection schedule",
    )

    assert document.sections[2].heading == "Recycling"
    assert document.sections[2].heading_path == (
        "Waste Collection",
        "Recycling",
    )


def test_h1_is_document_title_not_a_parent_section():
    html = """
    <main>
      <h1>Drinking Water</h1>
      <h2>Water testing</h2>
      <p>Testing information.</p>
    </main>
    """

    document = extract_hierarchical_page(html)

    assert document.title == "Drinking Water"
    assert len(document.sections) == 1
    assert document.sections[0].heading == "Water testing"
    assert "Drinking Water" not in document.sections[0].content


def test_preserves_accordion_title_and_content_without_duplication():
    html = """
    <main>
      <h1>Lead in Drinking Water</h1>
      <h2>Health effects</h2>
      <div class="accordion">
        <div class="accordion-item">
          <button class="accordion-item--toggle">
            Effects in babies
          </button>
          <div class="accordion-item--content">
            <p>Lead can affect brain development.</p>
            <ul>
              <li>Learning difficulties</li>
              <li>Developmental delays</li>
            </ul>
          </div>
        </div>
      </div>
    </main>
    """

    document = extract_hierarchical_page(html)

    content = document.sections[0].content

    assert "Effects in babies" in content
    assert "Lead can affect brain development." in content
    assert "Learning difficulties" in content
    assert "Developmental delays" in content
    assert content.count("Effects in babies") == 1
    assert content.count("Lead can affect brain development.") == 1


def test_preserves_table_headers_and_row_values():
    html = """
    <main>
      <h1>Service Information</h1>
      <h2>Contact details</h2>
      <table>
        <tr>
          <th>Service</th>
          <th>Phone</th>
        </tr>
        <tr>
          <td>Waste collection</td>
          <td>905-555-0100</td>
        </tr>
      </table>
    </main>
    """

    document = extract_hierarchical_page(html)
    content = document.sections[0].content

    assert "Service: Waste collection" in content
    assert "Phone: 905-555-0100" in content


def test_preserves_table_values_without_headers():
    html = """
    <main>
      <h1>Children's Dental Health</h1>
      <h2>Dental questions</h2>
      <table>
        <tr>
          <td>Does the child brush daily?</td>
          <td>Yes</td>
          <td>Brush twice a day.</td>
        </tr>
      </table>
    </main>
    """

    document = extract_hierarchical_page(html)
    content = document.sections[0].content

    assert "Column 1: Does the child brush daily?" in content
    assert "Column 2: Yes" in content
    assert "Column 3: Brush twice a day." in content


def test_preserves_nested_lists():
    html = """
    <main>
      <h1>Collection</h1>
      <h2>Preparation</h2>
      <ul>
        <li>
          Place items outside
          <ul>
            <li>Keep the sidewalk clear</li>
            <li>Use the correct container</li>
          </ul>
        </li>
        <li>Follow collection schedules</li>
      </ul>
    </main>
    """

    document = extract_hierarchical_page(html)
    content = document.sections[0].content

    assert "- Place items outside" in content
    assert "Keep the sidewalk clear" in content
    assert "Use the correct container" in content
    assert "- Follow collection schedules" in content


def test_creates_fallback_section_when_page_has_no_subheadings():
    html = """
    <main>
      <h1>City Information</h1>
      <p>This page contains introductory information.</p>
      <p>There are no secondary headings.</p>
    </main>
    """

    document = extract_hierarchical_page(html)

    assert len(document.sections) == 1
    assert document.sections[0].heading == "City Information"
    assert document.sections[0].heading_level == 1
    assert "introductory information" in document.sections[0].content
    assert "no secondary headings" in document.sections[0].content


def test_removes_navigation_and_footer_content():
    html = """
    <html>
      <body>
        <nav>Navigation should not appear.</nav>
        <main>
          <h1>Waste Collection</h1>
          <h2>Collection day</h2>
          <p>Collection happens weekly.</p>
        </main>
        <footer>Footer should not appear.</footer>
      </body>
    </html>
    """

    document = extract_hierarchical_page(html)
    content = " ".join(section.content for section in document.sections)

    assert "Collection happens weekly." in content
    assert "Navigation should not appear." not in content
    assert "Footer should not appear." not in content


def test_extracts_meta_description():
    html = """
    <html>
      <head>
        <meta
          name="description"
          content="Information about city services."
        />
      </head>
      <body>
        <main>
          <h1>City Services</h1>
          <h2>Overview</h2>
          <p>Available services.</p>
        </main>
      </body>
    </html>
    """

    document = extract_hierarchical_page(html)

    assert document.metadata["description"] == ("Information about city services.")


def test_parent_section_offsets_match_normalized_document():
    html = """
    <main>
      <h1>City Services</h1>
      <h2>Waste</h2>
      <p>Waste collection information.</p>
      <h2>Water</h2>
      <p>Water service information.</p>
    </main>
    """

    document = extract_hierarchical_page(html)

    first, second = document.sections

    assert first.start_char == 0
    assert first.end_char == len(first.content)
    assert second.start_char == first.end_char + 2
    assert second.end_char == second.start_char + len(second.content)


def test_rejects_empty_html():
    with pytest.raises(HierarchicalExtractionError):
        extract_hierarchical_page("")


def test_rejects_page_without_readable_content():
    html = """
    <html>
      <body>
        <main>
          <h1>Empty page</h1>
          <script>var ignored = true;</script>
        </main>
      </body>
    </html>
    """

    with pytest.raises(HierarchicalExtractionError):
        extract_hierarchical_page(html)


def test_removes_related_links_without_removing_article_content():
    html = """
    <html>
      <body>
        <main>
          <h1>Lead in Your Drinking Water</h1>
          <p>The Corrosion Control Program helps reduce lead exposure.</p>
          <div class="related-links">
            <div class="links-with-title">
              <div class="title">Related Pages</div>
              <ul>
                <li><a href="/replacement">Lead Water Service Replacement</a></li>
                <li><a href="/corrosion">Corrosion Control</a></li>
              </ul>
            </div>
          </div>
        </main>
      </body>
    </html>
    """

    document = extract_hierarchical_page(html)

    content = " ".join(section.content for section in document.sections)

    assert "The Corrosion Control Program helps reduce lead exposure." in content
    assert "Related Pages" not in content
    assert "Lead Water Service Replacement" not in content
    assert content.count("Corrosion Control") == 1


def test_removes_image_contact_cta():
    html = """
    <html>
      <body>
        <main>
          <h1>Lead in Your Drinking Water</h1>
          <p>Learn how to test your drinking water.</p>
          <div class="image-cta">
            <div class="image-cta--content">
              <div class="title">Contact Us</div>
              <div class="content">
                <p>For more information</p>
                <p><a href="tel:1234567890">Call 905-546-2489</a></p>
                <p><a href="/ask">Ask a Question</a></p>
              </div>
            </div>
          </div>
        </main>
      </body>
    </html>
    """

    document = extract_hierarchical_page(html)

    content = " ".join(section.content for section in document.sections)

    assert "Learn how to test your drinking water." in content
    assert "Contact Us" not in content
    assert "Call 905-546-2489" not in content
    assert "Ask a Question" not in content


def test_removes_embedded_iframes():
    html = """
    <html>
      <body>
        <main>
          <h1>Recycling</h1>
          <h2>Collection information</h2>
          <p>Blue box collection happens weekly.</p>
          <iframe src="https://example.com">
            External application content
          </iframe>
        </main>
      </body>
    </html>
    """

    document = extract_hierarchical_page(html)

    combined_content = " ".join(section.content for section in document.sections)

    assert "Blue box collection happens weekly." in combined_content
    assert "External application content" not in combined_content


def test_removes_citywide_alert_block():
    html = """
    <html>
      <body>
        <main>
          <h1>Blue Box and Recycling</h1>
          <h2>Sorting your recycling</h2>
          <p>Place accepted materials in your blue box.</p>

          <div class="block block- block-hami-alerts-block">
            <a href="/alert/happy-holidays-whats-open-closed"
               class="alert">
              <p class="alert-message">
                Happy Holidays: What's Open and Closed
              </p>
            </a>
          </div>
        </main>
      </body>
    </html>
    """

    document = extract_hierarchical_page(html)

    combined_content = " ".join(section.content for section in document.sections)

    assert "Place accepted materials in your blue box." in combined_content
    assert "Happy Holidays" not in combined_content


def test_extracts_quick_link_cards_as_separate_parent_sections():
    html = """
    <html>
      <head><title>Housing Supports | City of Hamilton</title></head>
      <body>
        <main>
          <h1>Housing Supports</h1>
          <section class="quick-links quick-links--default">
            <div class="quick-links--content">
              <div class="summary">
                <h3>Review subsidized housing programs.</h3>
              </div>
              <div class="quicklink-wrapper">
                <a href="/housing/eviction-prevention" class="quicklink">
                  <h3 class="quicklink__title">Eviction Prevention</h3>
                  <div class="quicklink--summary">
                    Review the toolkit to help tenants remain housed.
                  </div>
                </a>
              </div>
              <div class="quicklink-wrapper">
                <a href="/housing/rent-secure" class="quicklink">
                  <h3 class="quicklink__title">Rent Secure</h3>
                  <div class="quicklink--summary">
                    Helps bridge the affordability gap in rental housing.
                  </div>
                </a>
              </div>
            </div>
          </section>
        </main>
      </body>
    </html>
    """

    document = extract_hierarchical_page(html)

    assert document.title == "Housing Supports"
    assert len(document.sections) == 3

    assert document.sections[0].heading == "Housing Supports"
    assert "Review subsidized housing programs." in document.sections[0].content

    assert document.sections[1].heading == "Eviction Prevention"
    assert (
        "Review the toolkit to help tenants remain housed."
        in document.sections[1].content
    )
    assert "Official page: /housing/eviction-prevention" in document.sections[1].content

    assert document.sections[2].heading == "Rent Secure"
    assert (
        "Helps bridge the affordability gap in rental housing."
        in document.sections[2].content
    )
    assert "Official page: /housing/rent-secure" in document.sections[2].content
