from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from src.ingest.daymet import DaymetSchemaError, build_schema_report, parse_daymet_payload

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = PROJECT_ROOT / "data" / "raw" / "weather" / "daymet_iowa_point_2000.json"


@unittest.skipUnless(SAMPLE_PATH.is_file(), "requires the local Daymet sample")
class DaymetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))

    def test_sample_schema_and_checksum(self) -> None:
        report = build_schema_report(SAMPLE_PATH)
        self.assertEqual(report["schema_status"], "PASS")
        self.assertEqual(report["row_count"], 365)
        self.assertEqual(report["years"], [2000])
        self.assertEqual(report["location"], {"latitude": 42.0, "longitude": -93.5})
        self.assertEqual(
            report["sha256"],
            "C14069812BF7675A21FE6A3D8B851BD2F62EA2AD7ADE1EF5725688E403AC2358",
        )

    def test_parser_normalizes_raw_field_names(self) -> None:
        point = parse_daymet_payload(self.payload)
        first = next(point.records())
        self.assertEqual(set(first), {"year", "yday", "dayl", "prcp", "srad", "swe", "tmax", "tmin", "vp"})
        self.assertEqual(first["year"], 2000)
        self.assertEqual(first["yday"], 1)

    def test_inconsistent_column_lengths_fail(self) -> None:
        payload = copy.deepcopy(self.payload)
        payload["data"]["vp (Pa)"] = payload["data"]["vp (Pa)"][:-1]
        with self.assertRaisesRegex(DaymetSchemaError, "inconsistent lengths"):
            parse_daymet_payload(payload)

    def test_duplicate_day_fails(self) -> None:
        payload = copy.deepcopy(self.payload)
        payload["data"]["yday"][1] = 1
        with self.assertRaisesRegex(DaymetSchemaError, "duplicate year/yday"):
            parse_daymet_payload(payload)


if __name__ == "__main__":
    unittest.main()
