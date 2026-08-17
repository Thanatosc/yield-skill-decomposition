"""Build the versioned Iowa county-to-crop-reporting-district mapping."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PDF = PROJECT_ROOT / "data" / "raw" / "reference" / "usda_nass_iowa_ag_districts_map.pdf"
OUTPUT_CSV = PROJECT_ROOT / "configs" / "iowa_county_crd_v2023.csv"
REPORT_PATH = PROJECT_ROOT / "results" / "phase0" / "data" / "iowa_county_crd_v2023_report.json"

NASS_SOURCE_URL = (
    "https://www.nass.usda.gov/Statistics_by_State/Iowa/Publications/"
    "Crop_Report/IA_Ag_Districts_Map.pdf"
)
CENSUS_FIPS_REFERENCE = "https://www.census.gov/library/reference/code-lists/ansi.html#cou"
EXPECTED_RAW_SHA256 = "1ABCF237F35FD081814515DC03AF00AAC286EED26760770B413E38ACC8C4C958"

DISTRICTS = {
    "NW": {"district_number": 1, "asd_code_expected": "10", "district_name": "Northwest"},
    "NC": {"district_number": 2, "asd_code_expected": "20", "district_name": "North Central"},
    "NE": {"district_number": 3, "asd_code_expected": "30", "district_name": "Northeast"},
    "WC": {"district_number": 4, "asd_code_expected": "40", "district_name": "West Central"},
    "C": {"district_number": 5, "asd_code_expected": "50", "district_name": "Central"},
    "EC": {"district_number": 6, "asd_code_expected": "60", "district_name": "East Central"},
    "SW": {"district_number": 7, "asd_code_expected": "70", "district_name": "Southwest"},
    "SC": {"district_number": 8, "asd_code_expected": "80", "district_name": "South Central"},
    "SE": {"district_number": 9, "asd_code_expected": "90", "district_name": "Southeast"},
}

# Official Iowa county ANSI/FIPS order. Iowa county codes are the odd sequence 001..197.
IOWA_COUNTIES_FIPS_ORDER = (
    "Adair", "Adams", "Allamakee", "Appanoose", "Audubon", "Benton", "Black Hawk",
    "Boone", "Bremer", "Buchanan", "Buena Vista", "Butler", "Calhoun", "Carroll",
    "Cass", "Cedar", "Cerro Gordo", "Cherokee", "Chickasaw", "Clarke", "Clay",
    "Clayton", "Clinton", "Crawford", "Dallas", "Davis", "Decatur", "Delaware",
    "Des Moines", "Dickinson", "Dubuque", "Emmet", "Fayette", "Floyd", "Franklin",
    "Fremont", "Greene", "Grundy", "Guthrie", "Hamilton", "Hancock", "Hardin",
    "Harrison", "Henry", "Howard", "Humboldt", "Ida", "Iowa", "Jackson", "Jasper",
    "Jefferson", "Johnson", "Jones", "Keokuk", "Kossuth", "Lee", "Linn", "Louisa",
    "Lucas", "Lyon", "Madison", "Mahaska", "Marion", "Marshall", "Mills", "Mitchell",
    "Monona", "Monroe", "Montgomery", "Muscatine", "O'Brien", "Osceola", "Page",
    "Palo Alto", "Plymouth", "Pocahontas", "Polk", "Pottawattamie", "Poweshiek",
    "Ringgold", "Sac", "Scott", "Shelby", "Sioux", "Story", "Tama", "Taylor", "Union",
    "Van Buren", "Wapello", "Warren", "Washington", "Wayne", "Webster", "Winnebago",
    "Winneshiek", "Woodbury", "Worth", "Wright",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def extract_county_districts(path: Path) -> dict[str, str]:
    text = "\n".join((page.extract_text() or "") for page in PdfReader(path).pages)
    matches = re.findall(
        r"([A-Za-z][A-Za-z' ]*?)\s*-{2,}\s*(NW|NC|NE|WC|C|EC|SW|SC|SE)\b",
        text,
    )
    normalized = [(" ".join(name.split()), district) for name, district in matches]
    mapping = dict(normalized)
    if len(normalized) != 99 or len(mapping) != 99:
        raise ValueError(
            f"Expected 99 unique Iowa county entries in the NASS PDF, found "
            f"{len(normalized)} matches and {len(mapping)} unique counties"
        )
    expected = set(IOWA_COUNTIES_FIPS_ORDER)
    observed = set(mapping)
    if observed != expected:
        raise ValueError(
            f"NASS/Census county-name mismatch; missing={sorted(expected - observed)}, "
            f"unexpected={sorted(observed - expected)}"
        )
    return mapping


def build_rows(mapping: dict[str, str]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, county_name in enumerate(IOWA_COUNTIES_FIPS_ORDER, start=1):
        county_code = f"{2 * index - 1:03d}"
        abbreviation = mapping[county_name]
        district = DISTRICTS[abbreviation]
        rows.append(
            {
                "state_fips": "19",
                "county_code": county_code,
                "county_fips": f"19{county_code}",
                "county_name": county_name,
                "crd_abbr": abbreviation,
                "crd_number": district["district_number"],
                "crd_name": district["district_name"],
                "quickstats_asd_code_expected": district["asd_code_expected"],
            }
        )
    return rows


def write_outputs(rows: list[dict[str, object]]) -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    district_counts = Counter(str(row["crd_abbr"]) for row in rows)
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "STRUCTURAL_PASS_PENDING_USDA_LIVE_CROSSCHECK",
        "row_count": len(rows),
        "district_count": len(district_counts),
        "district_counts": dict(sorted(district_counts.items())),
        "source": {
            "provider": "USDA National Agricultural Statistics Service",
            "title": "CRD Map & County Listing",
            "url": NASS_SOURCE_URL,
        },
        "raw_file": {
            "path": str(RAW_PDF.relative_to(PROJECT_ROOT)),
            "size_bytes": RAW_PDF.stat().st_size,
            "sha256": sha256_file(RAW_PDF),
        },
        "fips_reference": {
            "provider": "U.S. Census Bureau",
            "url": CENSUS_FIPS_REFERENCE,
            "assignment": "Iowa county ANSI/FIPS order; odd county codes 001 through 197",
        },
        "output": str(OUTPUT_CSV.relative_to(PROJECT_ROOT)),
        "live_crosscheck": {
            "required": True,
            "fields": ["county_ansi", "asd_code", "asd_desc"],
            "note": "Run after the USDA QuickStats Iowa live pull; expected ASD codes remain explicitly labeled as expected until then.",
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    if not RAW_PDF.exists():
        raise FileNotFoundError(f"Missing official NASS source PDF: {RAW_PDF}")
    actual_hash = sha256_file(RAW_PDF)
    if actual_hash != EXPECTED_RAW_SHA256:
        raise ValueError(
            f"NASS source PDF checksum changed: expected {EXPECTED_RAW_SHA256}, got {actual_hash}"
        )
    mapping = extract_county_districts(RAW_PDF)
    rows = build_rows(mapping)
    write_outputs(rows)
    print(f"wrote {OUTPUT_CSV}")
    print(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
