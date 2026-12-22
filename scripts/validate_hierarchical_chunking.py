from pathlib import Path
from statistics import mean, median

from hamilton_assistant.ingestion.hierarchical_chunker import (
    chunk_parent_section,
)
from hamilton_assistant.ingestion.hierarchical_extractor import (
    extract_hierarchical_file,
)
from hamilton_assistant.ingestion.hierarchical_models import (
    HierarchicalChunkingError,
    HierarchicalExtractionError,
)

RAW_DATA_DIR = Path("data/raw")
MAX_CHILD_CHARS = 500
CHILD_OVERLAP = 75
SHORT_CHILD_THRESHOLD = 100


def main() -> None:
    html_files = sorted(RAW_DATA_DIR.glob("*.html"))

    total_sections = 0
    total_children = 0
    empty_sections = 0
    failed_files = []
    invalid_offsets = []
    child_sizes = []
    children_per_parent = []
    largest_children = []
    short_children = []

    for html_file in html_files:
        try:
            document = extract_hierarchical_file(html_file)

            for section in document.sections:
                total_sections += 1

                children = chunk_parent_section(
                    section,
                    max_chars=MAX_CHILD_CHARS,
                    overlap=CHILD_OVERLAP,
                )

                if not children:
                    empty_sections += 1
                    continue

                children_per_parent.append(len(children))
                total_children += len(children)

                for child in children:
                    child_size = len(child.content)
                    child_sizes.append(child_size)

                    if child_size > MAX_CHILD_CHARS:
                        invalid_offsets.append(
                            f"{html_file.name}: child exceeds size limit"
                        )

                    original_text = section.content[
                        child.start_char : child.end_char
                    ].strip()

                    if original_text != child.content:
                        invalid_offsets.append(
                            f"{html_file.name}: child offset mismatch"
                        )

                    if child.start_char < 0:
                        invalid_offsets.append(
                            f"{html_file.name}: negative child offset"
                        )

                    if child.end_char > len(section.content):
                        invalid_offsets.append(
                            f"{html_file.name}: child offset exceeds parent"
                        )

                    if child_size < SHORT_CHILD_THRESHOLD:
                        short_children.append(
                            (
                                child_size,
                                child.content,
                                section.heading,
                                html_file.name,
                            )
                        )

                    largest_children.append(
                        (
                            child_size,
                            section.heading,
                            html_file.name,
                        )
                    )

        except (HierarchicalExtractionError, HierarchicalChunkingError) as exc:
            failed_files.append((html_file.name, str(exc)))

    print("\nHierarchical Child Chunking Validation")
    print("--------------------------------------")
    print(f"HTML files found:          {len(html_files)}")
    print(f"Failed files:              {len(failed_files)}")
    print(f"Parent sections:           {total_sections}")
    print(f"Empty parent sections:     {empty_sections}")
    print(f"Total child chunks:        {total_children}")

    print("\nChunk configuration")
    print(f"Maximum child size:        {MAX_CHILD_CHARS}")
    print(f"Child overlap:             {CHILD_OVERLAP}")
    print(f"Short child threshold:     {SHORT_CHILD_THRESHOLD}")

    if child_sizes:
        print("\nChild chunk statistics")
        print(f"Smallest child:            {min(child_sizes)} characters")
        print(f"Average child:             {mean(child_sizes):.1f} characters")
        print(f"Median child:              {median(child_sizes):.1f} characters")
        print(f"Largest child:             {max(child_sizes)} characters")
        print(f"Average children/parent:  {mean(children_per_parent):.2f}")
        print(f"Maximum children/parent:  {max(children_per_parent)}")

    print("\nLargest child chunks")
    for size, heading, filename in sorted(
        largest_children,
        reverse=True,
    )[:5]:
        print(f"  {size} chars | {heading} | {filename}")

    print("\nChildren shorter than 100 characters")
    for size, content, heading, filename in sorted(short_children)[:20]:
        print(f"\n  {size} chars | {heading} | {filename}")
        print(f"  Content: {content!r}")

    print(f"\nTotal short children: {len(short_children)}")

    print("\nValidation errors")
    for error in invalid_offsets[:10]:
        print(f"  {error}")

    for filename, error in failed_files[:10]:
        print(f"  {filename}: {error}")

    if failed_files or invalid_offsets:
        raise SystemExit("\nValidation failed.")

    print("\nValidation passed.")


if __name__ == "__main__":
    main()
