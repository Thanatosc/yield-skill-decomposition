from __future__ import annotations

import csv
import json
from collections import Counter

import pytest

from scripts.build_illinois_asd_mapping import (
    ASD_CODES,
    COUNTY_LIST,
    EXPECTED_ASD_CODES_SHA256,
    EXPECTED_COUNTY_LIST_SHA256,
    MAP_PDF,
    OUTPUT_CSV,
    REPORT_PATH,
    build_rows,
    read_asd_codes,
    read_county_names,
    sha256_file,
)

pytestmark = pytest.mark.skipif(
    not all(path.is_file() for path in (ASD_CODES, COUNTY_LIST, MAP_PDF)),
    reason="requires local USDA mapping sources",
)


def test_official_usda_sources_agree_on_all_illinois_counties() -> None:
    codes = read_asd_codes()
    names = read_county_names()
    assert len(codes) == 102
    assert set(codes) == set(names)
    assert all(codes[county] == names[county]["district"] for county in codes)
    assert sha256_file(ASD_CODES) == EXPECTED_ASD_CODES_SHA256
    assert sha256_file(COUNTY_LIST) == EXPECTED_COUNTY_LIST_SHA256
    assert MAP_PDF.stat().st_size > 0


def test_generated_mapping_has_unique_fips_and_nine_districts() -> None:
    rows = build_rows()
    assert len(rows) == 102
    assert len({row["county_fips"] for row in rows}) == 102
    assert rows[0]["county_fips"] == "17001"
    assert rows[-1]["county_fips"] == "17203"
    assert rows[0]["asd_name"] == "West"
    assert len(Counter(row["quickstats_asd_code_expected"] for row in rows)) == 9


def test_written_artifacts_match_builder() -> None:
    expected = build_rows()
    with OUTPUT_CSV.open(encoding="utf-8", newline="") as stream:
        observed = list(csv.DictReader(stream))
    assert len(observed) == len(expected)
    assert observed[0]["county_fips"] == expected[0]["county_fips"]
    assert observed[-1]["county_fips"] == expected[-1]["county_fips"]
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert report["row_count"] == 102
    assert report["district_count"] == 9
    assert report["source_crosscheck"]["status"] == "PASS"
