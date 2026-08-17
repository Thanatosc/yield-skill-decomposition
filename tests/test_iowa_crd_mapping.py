from __future__ import annotations

import csv
import json
import unittest
from collections import Counter

from scripts.build_iowa_crd_mapping import (
    EXPECTED_RAW_SHA256,
    IOWA_COUNTIES_FIPS_ORDER,
    OUTPUT_CSV,
    RAW_PDF,
    REPORT_PATH,
    build_rows,
    extract_county_districts,
    sha256_file,
)


@unittest.skipUnless(RAW_PDF.is_file(), "requires the local USDA district map")
class IowaCrdMappingTests(unittest.TestCase):
    def test_official_pdf_parses_all_iowa_counties(self) -> None:
        mapping = extract_county_districts(RAW_PDF)
        self.assertEqual(set(mapping), set(IOWA_COUNTIES_FIPS_ORDER))
        self.assertEqual(len(mapping), 99)
        self.assertEqual(set(mapping.values()), {"NW", "NC", "NE", "WC", "C", "EC", "SW", "SC", "SE"})
        self.assertEqual(sha256_file(RAW_PDF), EXPECTED_RAW_SHA256)

    def test_generated_mapping_has_unique_fips_and_nine_districts(self) -> None:
        rows = build_rows(extract_county_districts(RAW_PDF))
        self.assertEqual(len(rows), 99)
        self.assertEqual(len({row["county_fips"] for row in rows}), 99)
        self.assertEqual(rows[0]["county_fips"], "19001")
        self.assertEqual(rows[-1]["county_fips"], "19197")
        self.assertEqual(rows[0]["crd_abbr"], "SW")
        self.assertEqual(rows[-1]["crd_abbr"], "NC")
        self.assertEqual(len(Counter(row["crd_abbr"] for row in rows)), 9)

    def test_written_artifacts_match_builder(self) -> None:
        expected = build_rows(extract_county_districts(RAW_PDF))
        with OUTPUT_CSV.open(encoding="utf-8", newline="") as stream:
            observed = list(csv.DictReader(stream))
        self.assertEqual(len(observed), 99)
        self.assertEqual(observed[0]["county_fips"], expected[0]["county_fips"])
        self.assertEqual(observed[-1]["county_fips"], expected[-1]["county_fips"])
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(report["row_count"], 99)
        self.assertEqual(report["district_count"], 9)
        self.assertEqual(report["raw_file"]["sha256"], EXPECTED_RAW_SHA256)


if __name__ == "__main__":
    unittest.main()
