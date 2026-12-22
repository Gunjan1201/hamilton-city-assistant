
import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


ROOT = Path(__file__).resolve().parents[3]

INVENTORY_FILE = ROOT / "config" / "ingestion_sources.json"
EXPANSION_FILE = ROOT / "config" / "ingestion_sources_expansion.json"

DISCOVERY_QUALITY_FILE = (
    ROOT / "artifacts" / "discovery" / "quality_sample.json"
)

DISCOVERY_OUTPUT_FILE = (
    ROOT / "artifacts" / "discovery" / "category_inventory.json"
)

TAXONOMY_OUTPUT_FILE = (
    ROOT / "artifacts" / "discovery" / "taxonomy_mapping_report.json"
)


# Expansion URL sections mapped to established service categories.
# These mappings are proposals and should be reviewed before adoption.
CATEGORY_MAPPING = {
    "planning-development": {
        "planning-policies-guidelines": "planning",
        "planning-applications": "planning_applications",
        "official-plan": "official_plan",
        "heritage-properties": "heritage",
        "waterfront-redevelopment": "waterfront_redevelopment",
        "planning-design-studies": "planning_studies",
        "zoning": "planning",
        "growth-planning-grids": "planning",
        "committee-adjustment-delegated-consent-authority": "planning_applications",
        "development-charges": "planning",
        "development-charges-community-benefits-charges-parkland": "planning",
        "design-review-panel": "planning",
        "employment-area-inventory": "planning",
        "financial-incentives-community-improvement-plans": "planning",
        "planning-permitting-licensing-by-law-system": "planning",
        "root": "planning",
        "environmentally-significant-areas-impact-evaluation-group": "environment",
    },
    "public-health": {
        "vaccines-immunizations": "vaccines_immunizations",
        "healthy-schools": "healthy_schools",
        "parenting": "parenting",
        "environmental-health-hazards": "environmental_health",
        "alcohol-drugs-gambling": "public_health",
        "diseases-conditions": "public_health",
        "breastfeeding": "public_health",
        "food-nutrition": "public_health",
        "food-and-nutrition": "public_health",
        "food-safety": "public_health",
        "health-care-professionals": "public_health",
        "health-inspection-results": "public_health",
        "healthy-pregnancy": "public_health",
        "mental-health": "public_health",
        "mental-health-services": "public_health",
        "smoking-vaping": "public_health",
        "sexual-health": "public_health",
        "community-health-data": "public_health",
        "physical-activity": "public_health",
        "public-health-services-annual-report": "public_health",
        "visual-health": "public_health",
        "root": "public_health",
        "dental-health": "public_health",
    },
    "transportation": {
        "biking-cyclists": "getting_around",
        "driving-traffic": "getting_around",
        "parking": "getting_around",
        "streets-sidewalks": "getting_around",
        "walking-pedestrians": "getting_around",
        "smart-commute": "getting_around",
        "school-zones-safety-tips": "getting_around",
        "accessible-transit": "transit",
        "riding-hsr": "transit",
        "fares": "transit",
        "schedule-route-tools": "transit",
        "hsr-next": "transit",
        "root": "getting_around",
    },
    "plans-strategies": {
        "housing-hamilton": "housing",
        "light-rail-transit-lrt": "transit",
        "master-plans-studies": "plans_strategies",
        "strategies": "plans_strategies",
    },
}


# Categories already present in the original manifest.
EXISTING_CATEGORIES = {
    "getting_around",
    "public_health",
    "construction_permits",
    "transit",
    "waste_recycling",
    "water_wastewater",
    "emergency_services",
    "planning",
    "home_property",
    "recreation",
    "parks",
    "housing",
    "property_taxes",
    "animals_pets",
    "environment",
    "cityhousing",
    "early_years",
}


CATEGORY_LABELS = {
    "getting_around": "Getting Around",
    "public_health": "Public Health",
    "construction_permits": "Construction & Permits",
    "transit": "Transit",
    "waste_recycling": "Waste & Recycling",
    "water_wastewater": "Water & Wastewater",
    "emergency_services": "Emergency Services",
    "planning": "Planning",
    "home_property": "Home & Property",
    "recreation": "Recreation",
    "parks": "Parks",
    "housing": "Housing",
    "property_taxes": "Property Taxes",
    "animals_pets": "Animals & Pets",
    "environment": "Environment",
    "cityhousing": "CityHousing",
    "early_years": "Early Years & Child Care",
    "planning_applications": "Planning Applications",
    "official_plan": "Official Plan",
    "heritage": "Heritage",
    "waterfront_redevelopment": "Waterfront Redevelopment",
    "planning_studies": "Planning & Design Studies",
    "vaccines_immunizations": "Vaccines & Immunizations",
    "healthy_schools": "Healthy Schools",
    "parenting": "Parenting",
    "environmental_health": "Environmental Health",
    "plans_strategies": "Plans & Strategies",
}

def get_category(url: str) -> tuple[str, str] | None:
    """Classify a City of Hamilton URL for the discovery inventory."""

    parsed = urlsplit(normalize_url(url))
    parts = [
        part
        for part in parsed.path.strip("/").split("/")
        if part
    ]

    if not parts:
        return "homepage", "Homepage"

    first_segment = parts[0]
    second_segment = parts[1] if len(parts) > 1 else ""

    if first_segment == "environmental-assessments":
        return None

    if (
        first_segment == "people-programs"
        and second_segment in {"getting-around", "hsr"}
    ):
        return "transportation", "Transportation"

    if (
        first_segment == "build-invest-grow"
        and second_segment in {
            "operating-business",
            "starting-small-business",
        }
    ):
        return "business-services", "Business Services"

    return (
        f"{first_segment}/{second_segment}",
        second_segment.replace("-", " ").title(),
    )


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/") or "/"

    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            path,
            parts.query,
            "",
        )
    )


def get_url_sections(url: str) -> tuple[str, str, str]:
    segments = [
        segment
        for segment in urlsplit(url).path.strip("/").split("/")
        if segment
    ]

    website_section = segments[2] if len(segments) >= 3 else "root"

    return (
        segments[0] if len(segments) >= 1 else "root",
        segments[1] if len(segments) >= 2 else "root",
        website_section,
    )


def load_manifest(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    sources = manifest.get("sources")

    if not isinstance(sources, list):
        raise ValueError(f"Manifest has no valid sources list: {path}")

    return sources


def classify_expansion_source(
    topic: str,
    website_section: str,
) -> tuple[str | None, str]:
    topic_mapping = CATEGORY_MAPPING.get(topic)

    if topic_mapping is None:
        return None, "manual_review"

    category = topic_mapping.get(website_section)

    if category is None:
        return None, "manual_review"

    status = (
        "reused"
        if category in EXISTING_CATEGORIES
        else "new_category"
    )

    return category, status


def build_taxonomy_report() -> dict:
    original_sources = load_manifest(INVENTORY_FILE)
    expansion_sources = load_manifest(EXPANSION_FILE)

    original_by_url = {}

    for source in original_sources:
        url = normalize_url(source["url"])

        if url in original_by_url:
            raise ValueError(
                f"Duplicate URL in original manifest: {url}"
            )

        original_by_url[url] = source

    expansion_urls = set()

    for source in expansion_sources:
        url = normalize_url(source["url"])

        if url in expansion_urls:
            raise ValueError(
                f"Duplicate URL in expansion manifest: {url}"
            )

        if url in original_by_url:
            raise ValueError(
                f"Expansion URL already exists in original manifest: {url}"
            )

        expansion_urls.add(url)

    records = []

    # Preserve the existing classifications of all original sources.
    for source in original_sources:
        url = normalize_url(source["url"])
        section, subsection, website_section = get_url_sections(url)

        records.append(
            {
                "url": url,
                "title": source.get("title", "Untitled"),
                "source_manifest": "original",
                "topic": section,
                "category": source.get("category"),
                "category_label": CATEGORY_LABELS.get(
                    source.get("category"),
                    source.get("category", "Unclassified"),
                ),
                "website_section": website_section,
                "priority": source.get("priority"),
                "inventory_title": source.get("inventory_title"),
                "classification_status": "existing",
            }
        )

    # Propose classifications for expansion sources.
    for source in expansion_sources:
        url = normalize_url(source["url"])
        _, _, website_section = get_url_sections(url)

        topic = source.get("category", "")

        category, status = classify_expansion_source(
            topic,
            website_section,
        )

        records.append(
            {
                "url": url,
                "title": source.get("title", "Untitled"),
                "source_manifest": "expansion",
                "topic": topic,
                "category": category,
                "category_label": CATEGORY_LABELS.get(category),
                "website_section": website_section,
                "priority": source.get("priority"),
                "inventory_title": source.get("inventory_title"),
                "classification_status": status,
            }
        )

    category_counts = Counter(
        record["category"]
        for record in records
        if record["category"]
    )

    status_counts = Counter(
        record["classification_status"]
        for record in records
    )

    categories = []

    for category, count in sorted(category_counts.items()):
        categories.append(
            {
                "category": category,
                "label": CATEGORY_LABELS.get(category, category),
                "page_count": count,
            }
        )

    manual_review = [
        record
        for record in records
        if record["classification_status"] == "manual_review"
    ]

    return {
        "report_type": "proposed_service_taxonomy",
        "original_source_count": len(original_sources),
        "expansion_source_count": len(expansion_sources),
        "total_source_count": len(records),
        "category_count": len(category_counts),
        "classification_status_counts": dict(status_counts),
        "categories": categories,
        "manual_review_count": len(manual_review),
        "manual_review": manual_review,
        "sources": sorted(
            records,
            key=lambda record: (
                record["source_manifest"],
                record["topic"] or "",
                record["category"] or "",
                record["title"].lower(),
            ),
        ),
    }


def run_taxonomy_report(output_file: Path) -> None:
    report = build_taxonomy_report()

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print("\n===== PROPOSED SERVICE TAXONOMY =====")
    print(f"Original sources:       {report['original_source_count']}")
    print(f"Expansion sources:      {report['expansion_source_count']}")
    print(f"Total sources:          {report['total_source_count']}")
    print(f"Categories:             {report['category_count']}")

    print("\n===== CLASSIFICATION STATUS =====")

    for status, count in sorted(
        report["classification_status_counts"].items()
    ):
        print(f"{status:<20} {count:>5}")

    print("\n===== PAGES BY CATEGORY =====")

    for category in report["categories"]:
        print(
            f"{category['category']:<35} "
            f"{category['page_count']:>5}"
        )

    print(f"\nManual review required: {report['manual_review_count']}")
    print(f"\nReport saved to: {output_file}")


# Preserve the previous discovery inventory functionality.
def run_discovery_inventory(output_file: Path) -> None:
    with DISCOVERY_QUALITY_FILE.open("r", encoding="utf-8") as file:
        quality = json.load(file)

    inventory_sources = load_manifest(INVENTORY_FILE)

    existing_urls = {
        normalize_url(source["url"])
        for source in inventory_sources
    }

    categories = {}
    seen_urls = set()

    for page in quality.get("results", []):
        if page.get("status") != "passed":
            continue

        url = page.get("final_url") or page.get("url")

        if not url:
            continue

        normalized_url = normalize_url(url)

        if normalized_url in existing_urls or normalized_url in seen_urls:
            continue

        seen_urls.add(normalized_url)

        _, _, website_section = get_url_sections(normalized_url)

        if website_section == "root":
            category_key = "homepage"
            category_label = "Homepage"
        else:
            category_key = website_section
            category_label = website_section.replace("-", " ").title()

        categories.setdefault(category_key, []).append(
            {
                "url": normalized_url,
                "title": page.get("title") or "Untitled",
                "word_count": page.get("word_count", 0),
                "category": category_label,
            }
        )

    results = []

    for key, pages in categories.items():
        pages.sort(
            key=lambda page: (
                -page["word_count"],
                page["title"].lower(),
            )
        )

        results.append(
            {
                "category_key": key,
                "category": pages[0]["category"],
                "available_pages": len(pages),
                "total_words": sum(
                    page["word_count"] for page in pages
                ),
                "sample_pages": pages[:5],
                "pages": pages,
            }
        )

    results.sort(
        key=lambda category: (
            -category["available_pages"],
            category["category"].lower(),
        )
    )

    report = {
        "existing_source_count": len(existing_urls),
        "quality_passed_count": sum(
            1
            for page in quality.get("results", [])
            if page.get("status") == "passed"
        ),
        "new_candidate_count": sum(
            category["available_pages"] for category in results
        ),
        "category_count": len(results),
        "categories": results,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print(f"Discovery inventory saved to: {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build City of Hamilton service category inventories."
    )

    parser.add_argument(
        "--mode",
        choices=["taxonomy", "discovery"],
        default="taxonomy",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    if args.mode == "taxonomy":
        output = args.output or TAXONOMY_OUTPUT_FILE
        run_taxonomy_report(output)
    else:
        output = args.output or DISCOVERY_OUTPUT_FILE
        run_discovery_inventory(output)


if __name__ == "__main__":
    main()
