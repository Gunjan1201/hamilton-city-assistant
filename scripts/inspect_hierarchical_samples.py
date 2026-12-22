from pathlib import Path

from hamilton_assistant.ingestion.hierarchical_extractor import (
    extract_hierarchical_file,
)

SAMPLES = {
    "Lead water page (accordion)": (
        "01e6077d8cf05f54ce214e00d5d9d8a956bdd902611fddd6f645eca712d542a8.html"
    ),
    "Children's dental health (table)": (
        "11b79331335662c6aa4ed7abbe2ad032c724c4ddb03d7c3f046d738b1f25b7f1.html"
    ),
}


def main() -> None:
    raw_dir = Path("data/raw")

    for label, filename in SAMPLES.items():
        path = raw_dir / filename

        print(f"\n{'=' * 80}")
        print(label)
        print(f"File: {filename}")
        print("=" * 80)

        if not path.exists():
            print("File not found.")
            continue

        document = extract_hierarchical_file(path)
        print(f"Title: {document.title}")

        for section in document.sections:
            print(f"\n--- {section.heading} ---")
            print(f"Heading path: {' > '.join(section.heading_path)}")
            print(section.content[:2500])


if __name__ == "__main__":
    main()
