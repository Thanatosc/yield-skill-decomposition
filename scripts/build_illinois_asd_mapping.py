"""Build the versioned Illinois county-to-agricultural-statistics-district map."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASD_CODES = PROJECT_ROOT / "data" / "raw" / "reference" / "nass_asds2009.csv"
COUNTY_LIST = PROJECT_ROOT / "data" / "raw" / "reference" / "nass_county_list.txt"
MAP_PDF = PROJECT_ROOT / "data" / "raw" / "reference" / "nass_illinois_ag_districts_map.pdf"
OUTPUT_CSV = PROJECT_ROOT / "configs" / "illinois_county_asd_v2009.csv"
REPORT_PATH = PROJECT_ROOT / "results" / "phase2" / "preflight" / "illinois_county_asd_v2009_report.json"

ASD_CODES_URL = (
    "https://www.nass.usda.gov/Research_and_Science/Cropland/docs/asds2009.csv"
)
COUNTY_LIST_URL = (
    "https://www.nass.usda.gov/Data_and_Statistics/County_Data_Files/"
    "Frequently_Asked_Questions/county_list.txt"
)
MAP_URL = "https://www.nass.usda.gov/Charts_and_Maps/Crops_County/boundary_maps/il.pdf"

EXPECTED_ASD_CODES_SHA256 = "83D35B3C13029AE1DFAE9BAA8B14F59E85F0DE082944A8B2B6EF2A4480DD08D7"
EXPECTED_COUNTY_LIST_SHA256 = "0EF8A6E8144F9A14F3CEA03A2D002712747B1ED2C0951BBE50525574C553F9F6"

DISTRICTS = {
    "10": {"abbr": "NW", "number": 1, "name": "Northwest"},
    "20": {"abbr": "NE", "number": 2, "name": "Northeast"},
    "30": {"abbr": "W", "number": 3, "name": "West"},
    "40": {"abbr": "C", "number": 4, "name": "Central"},
    "50": {"abbr": "E", "number": 5, "name": "East"},
    "60": {"abbr": "WSW", "number": 6, "name": "West Southwest"},
    "70": {"abbr": "ESE", "number": 7, "name": "East Southeast"},
    "80": {"abbr": "SW", "number": 8, "name": "Southwest"},
    "90": {"abbr": "SE", "number": 9, "name": "Southeast"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_asd_codes(path: Path = ASD_CODES) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    mapping: dict[str, str] = {}
    for row in rows:
        if str(row.get("state") or "").zfill(2) != "17":
            continue
        district = str(row.get("district") or "").zfill(2)
        county = str(row.get("county") or "").zfill(3)
        if district not in DISTRICTS or county in {"000", "888", "999"}:
            continue
        if not county.isdigit() or county in mapping:
            raise ValueError(f"invalid or duplicate Illinois county code: {county!r}")
        mapping[county] = district
    if len(mapping) != 102:
        raise ValueError(f"expected 102 Illinois counties in ASD table, found {len(mapping)}")
    return mapping


def read_county_names(path: Path = COUNTY_LIST) -> dict[str, dict[str, str]]:
    pattern = re.compile(r"^17\s+(\d{2})\s+(\d{3})\s+(.+?)\s+([12])\s*$")
    output: dict[str, dict[str, str]] = {}
    for line in path.read_text(encoding="utf-8", errors="strict").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        district, county, name, history_flag = match.groups()
        if history_flag != "1" or district not in DISTRICTS or county in {"000", "888", "999"}:
            continue
        if county in output:
            raise ValueError(f"duplicate current Illinois county in county_list.txt: {county}")
        output[county] = {"district": district, "name": " ".join(name.split())}
    if len(output) != 102:
        raise ValueError(f"expected 102 current Illinois counties, found {len(output)}")
    return output


def build_rows(
    asd_codes: dict[str, str] | None = None,
    county_names: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    codes = asd_codes or read_asd_codes()
    names = county_names or read_county_names()
    if set(codes) != set(names):
        raise ValueError(
            "USDA ASD/county-list mismatch; "
            f"missing_names={sorted(set(codes) - set(names))}, "
            f"missing_codes={sorted(set(names) - set(codes))}"
        )
    rows: list[dict[str, Any]] = []
    for county in sorted(codes):
        district_code = codes[county]
        if names[county]["district"] != district_code:
            raise ValueError(
                f"USDA district sources disagree for county 17{county}: "
                f"{district_code} != {names[county]['district']}"
            )
        district = DISTRICTS[district_code]
        rows.append(
            {
                "state_fips": "17",
                "county_code": county,
                "county_fips": f"17{county}",
                "county_name": names[county]["name"],
                "asd_abbr": district["abbr"],
                "asd_number": district["number"],
                "asd_name": district["name"],
                "quickstats_asd_code_expected": district_code,
            }
        )
    return rows


def write_outputs(rows: list[dict[str, Any]]) -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(str(row["quickstats_asd_code_expected"]) for row in rows)
    source_files = []
    for path, title, url in (
        (ASD_CODES, "National State, ASD, and county code table", ASD_CODES_URL),
        (COUNTY_LIST, "Listing of Counties and Districts used by USDA-NASS", COUNTY_LIST_URL),
        (MAP_PDF, "Illinois district and county boundary map", MAP_URL),
    ):
        source_files.append(
            {
                "title": title,
                "provider": "USDA National Agricultural Statistics Service",
                "url": url,
                "path": str(path.relative_to(PROJECT_ROOT)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "STRUCTURAL_PASS_PENDING_QUICKSTATS_LIVE_CROSSCHECK",
        "row_count": len(rows),
        "district_count": len(counts),
        "district_counts": dict(sorted(counts.items())),
        "source_files": source_files,
        "source_crosscheck": {
            "status": "PASS",
            "independent_machine_readable_sources": 2,
            "map_visual_reference_present": MAP_PDF.exists(),
            "note": (
                "asds2009.csv and county_list.txt independently agree on all 102 county/ASD "
                "pairs; the official PDF is retained as a visual boundary reference."
            ),
        },
        "output": str(OUTPUT_CSV.relative_to(PROJECT_ROOT)),
        "live_crosscheck": {
            "required": True,
            "fields": ["county_ansi", "asd_code", "asd_desc"],
            "note": "Run against each Illinois QuickStats crop envelope before formal Phase 2.",
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    required = (ASD_CODES, COUNTY_LIST, MAP_PDF)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing official Illinois ASD sources: {missing}")
    if sha256_file(ASD_CODES) != EXPECTED_ASD_CODES_SHA256:
        raise ValueError("USDA asds2009.csv checksum changed; review before rebuilding")
    if sha256_file(COUNTY_LIST) != EXPECTED_COUNTY_LIST_SHA256:
        raise ValueError("USDA county_list.txt checksum changed; review before rebuilding")
    rows = build_rows()
    write_outputs(rows)
    print(f"wrote {OUTPUT_CSV}")
    print(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
