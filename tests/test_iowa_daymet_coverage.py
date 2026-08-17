from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts.build_iowa_daymet_coverage import (
    CRD_PATH,
    GAZETTEER_PATH,
    build_county_points,
    build_daymet_url,
    expected_year_counts,
    read_census_gazetteer,
    read_crd_mapping,
    validate_daymet_payload,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = PROJECT_ROOT / "data" / "raw" / "weather" / "daymet_iowa_point_2000.json"


@unittest.skipUnless(
    GAZETTEER_PATH.is_file() and FIXTURE_PATH.is_file(),
    "requires local Census and Daymet source files",
)
class IowaDaymetCoverageTests(unittest.TestCase):
    def test_gazetteer_and_crd_join_covers_all_counties(self) -> None:
        gazetteer = read_census_gazetteer(GAZETTEER_PATH)
        crd = read_crd_mapping(CRD_PATH)
        points = build_county_points(gazetteer, crd)
        self.assertEqual(len(points), 99)
        self.assertEqual(len({point["county_fips"] for point in points}), 99)
        self.assertEqual(points[0]["county_fips"], "19001")
        self.assertEqual(points[-1]["county_fips"], "19197")
        self.assertTrue(all(-90 <= point["latitude"] <= 90 for point in points))
        self.assertTrue(all(-180 <= point["longitude"] <= 180 for point in points))

    def test_daymet_url_uses_full_date_range_and_json(self) -> None:
        url = build_daymet_url(41.328528, -94.478164, 2000, 2024)
        self.assertIn("start=2000-01-01", url)
        self.assertIn("end=2024-12-31", url)
        self.assertIn("format=json", url)
        self.assertIn("vars=dayl%2Cprcp%2Csrad%2Cswe%2Ctmax%2Ctmin%2Cvp", url)

    def test_expected_no_leap_calendar_counts(self) -> None:
        counts = expected_year_counts(2000, 2024)
        self.assertEqual(sum(counts.values()), 9125)
        self.assertEqual(counts["2000"], 365)
        self.assertEqual(counts["2024"], 365)

    def test_fixture_passes_single_year_validation(self) -> None:
        payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        report = validate_daymet_payload(
            payload,
            latitude=42.0,
            longitude=-93.5,
            start_year=2000,
            end_year=2000,
        )
        self.assertEqual(report["row_count"], 365)
        self.assertEqual(report["counts_by_year"], {"2000": 365})


if __name__ == "__main__":
    unittest.main()
