from collections import Counter
from pathlib import Path

from hamilton_assistant.ingestion.hierarchical_extractor import (
    extract_hierarchical_file,
)
from hamilton_assistant.ingestion.hierarchical_models import (
    HierarchicalExtractionError,
)


def main() -> None:
    raw_dir = Path("data/raw")
    html_files = sorted(raw_dir.glob("*.html"))

    if not html_files:
        raise SystemExit(f"No HTML files found in {raw_dir.resolve()}")

    total_sections = 0
    empty_sections = 0
    errors: list[tuple[str, str]] = []
    section_counts: list[int] = []
    heading_levels: Counter[int] = Counter()

    accordion_pages: list[str] = []
    table_pages: list[str] = []

    for file_path in html_files:
        try:
            document = extract_hierarchical_file(file_path)
        except HierarchicalExtractionError as exc:
            errors.append((file_path.name, str(exc)))
            continue

        total_sections += len(document.sections)
        section_counts.append(len(document.sections))

        for section in document.sections:
            if not section.content.strip():
                empty_sections += 1
            heading_levels[section.heading_level] += 1

            if "accordion-item" in section.content:
                accordion_pages.append(file_path.name)

        # Check the original HTML for tables and accordion structures.
        html = file_path.read_text(encoding="utf-8")
        if "<table" in html.lower():
            table_pages.append(file_path.name)
        if "accordion-item--toggle" in html:
            accordion_pages.append(file_path.name)

    successful = len(html_files) - len(errors)

    print("\nHierarchical Extraction Validation")
    print("----------------------------------")
    print(f"HTML files found:       {len(html_files)}")
    print(f"Successfully extracted: {successful}")
    print(f"Failed extractions:     {len(errors)}")
    print(f"Total parent sections:  {total_sections}")
    print(f"Empty parent sections:  {empty_sections}")

    if section_counts:
        print(
            f"Average sections/page:  {sum(section_counts) / len(section_counts):.2f}"
        )
        print(f"Maximum sections/page:  {max(section_counts)}")

    print("\nParent heading levels")
    for level, count in sorted(heading_levels.items()):
        print(f"  H{level}: {count}")

    print("\nSpecial content coverage")
    print(f"Pages containing tables:     {len(set(table_pages))}")
    print(f"Pages containing accordions: {len(set(accordion_pages))}")

    if errors:
        print("\nExtraction errors")
        for filename, error in errors:
            print(f"  {filename}: {error}")

    if successful:
        print("\nSample extracted document")
        sample = extract_hierarchical_file(html_files[0])
        print(f"  Title: {sample.title}")
        print(f"  Sections: {len(sample.sections)}")

        for section in sample.sections[:3]:
            print(f"\n  Heading: {section.heading}")
            print(f"  Path: {' > '.join(section.heading_path)}")
            print(f"  Content preview: {section.content[:250]}")

    if errors or empty_sections:
        raise SystemExit("\nValidation needs attention.")

    print("\nValidation passed.")


if __name__ == "__main__":
    main()
