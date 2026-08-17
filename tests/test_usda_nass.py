from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ingest.usda_nass import (
    MissingApiKeyError,
    NassApiError,
    NassYieldQuery,
    audit_response_scope,
    build_exact_year_query_params,
    build_live_report,
    build_query_params,
    county_year_contract,
    crosscheck_crd_rows,
    evaluate_live_gate,
    fetch_quickstats,
    fetch_quickstats_by_year,
    immutable_write_json,
    main,
    normalize_yield_rows,
    parse_nass_value,
    partition_target_county_rows,
    summarize_rows,
    yield_query_for_crop,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = PROJECT_ROOT / ".tmp"


class FakeResponse:
    def __init__(self, payload, status_code: int = 200, text: str = "") -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls = []

    def get(self, url, *, params, timeout):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return self.response


class RaisingSession:
    def get(self, url, *, params, timeout):
        raise RuntimeError(f"request URL exposed {params['key']}")


class FlakySession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls = 0

    def get(self, url, *, params, timeout):
        self.calls += 1
        if self.calls == 1:
            raise ConnectionError("transient incomplete response")
        return self.response


class SequencedSession:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls = []

    def get(self, url, *, params, timeout):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return self.responses.pop(0)


def fixture_row(value: str = "205.0") -> dict[str, str]:
    return {
        "year": "2024",
        "state_alpha": "IA",
        "state_fips_code": "19",
        "county_code": "001",
        "county_ansi": "001",
        "county_name": "ADAIR",
        "asd_code": "70",
        "asd_desc": "SOUTHWEST",
        "source_desc": "SURVEY",
        "sector_desc": "CROPS",
        "group_desc": "FIELD CROPS",
        "commodity_desc": "CORN",
        "class_desc": "ALL CLASSES",
        "statisticcat_desc": "YIELD",
        "agg_level_desc": "COUNTY",
        "freq_desc": "ANNUAL",
        "short_desc": "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE",
        "unit_desc": "BU / ACRE",
        "prodn_practice_desc": "ALL PRODUCTION PRACTICES",
        "util_practice_desc": "GRAIN",
        "domain_desc": "TOTAL",
        "domaincat_desc": "NOT SPECIFIED",
        "reference_period_desc": "YEAR",
        "Value": value,
        "CV (%)": "",
    }


class UsdaNassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)

    def test_query_parameters_cover_iowa_county_yield(self) -> None:
        params = build_query_params(NassYieldQuery(), "fake-key")
        expected = {
            "key": "fake-key",
            "source_desc": "SURVEY",
            "sector_desc": "CROPS",
            "group_desc": "FIELD CROPS",
            "commodity_desc": "CORN",
            "statisticcat_desc": "YIELD",
            "agg_level_desc": "COUNTY",
            "state_alpha": "IA",
            "year__GE": "2000",
            "year__LE": "2024",
            "freq_desc": "ANNUAL",
            "unit_desc": "BU / ACRE",
            "class_desc": "ALL CLASSES",
            "prodn_practice_desc": "ALL PRODUCTION PRACTICES",
            "util_practice_desc": "GRAIN",
            "domain_desc": "TOTAL",
            "domaincat_desc": "NOT SPECIFIED",
            "reference_period_desc": "YEAR",
            "short_desc": "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE",
            "format": "JSON",
        }
        self.assertEqual(params, expected)

    def test_phase2_crop_factory_freezes_corn_and_soybean_identities(self) -> None:
        corn = yield_query_for_crop("IL", "corn", start_year=2024, end_year=2024)
        soy = yield_query_for_crop("IA", "soybeans", start_year=2024, end_year=2024)
        self.assertEqual(corn.util_practice_desc, "GRAIN")
        self.assertEqual(corn.short_desc, "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE")
        self.assertEqual(soy.commodity_desc, "SOYBEANS")
        self.assertEqual(soy.util_practice_desc, "ALL UTILIZATION PRACTICES")
        self.assertEqual(soy.short_desc, "SOYBEANS - YIELD, MEASURED IN BU / ACRE")

    def test_exact_year_query_replaces_unreliable_range_filters(self) -> None:
        query = NassYieldQuery(start_year=2023, end_year=2024)
        params = build_exact_year_query_params(query, "fake-key", 2024)
        self.assertNotIn("year__GE", params)
        self.assertNotIn("year__LE", params)
        self.assertEqual(params["year"], "2024")
        with self.assertRaises(ValueError):
            build_exact_year_query_params(query, "fake-key", 2025)

    def test_fetch_by_year_issues_one_exact_request_per_year(self) -> None:
        row_2023 = fixture_row()
        row_2023["year"] = "2023"
        session = SequencedSession(
            [
                FakeResponse({"data": [row_2023]}),
                FakeResponse({"data": [fixture_row()]}),
            ]
        )
        payload = fetch_quickstats_by_year(
            NassYieldQuery(start_year=2023, end_year=2024),
            api_key="fake-key",
            session=session,
        )
        self.assertEqual(payload["request_strategy"], "exact_year_requests")
        self.assertEqual(payload["request_count"], 2)
        self.assertEqual([call["params"]["year"] for call in session.calls], ["2023", "2024"])
        self.assertTrue(all("year__LE" not in call["params"] for call in session.calls))
        self.assertTrue(all(item["query"]["key"] == "<REDACTED>" for item in payload["requests"]))

    def test_fetch_by_year_retries_transient_transport_once(self) -> None:
        session = FlakySession(FakeResponse({"data": [fixture_row()]}))
        payload = fetch_quickstats_by_year(
            NassYieldQuery(start_year=2024, end_year=2024),
            api_key="fake-key",
            session=session,
            retry_delays=(0.0,),
        )
        self.assertEqual(session.calls, 2)
        self.assertEqual(payload["requests"][0]["transport_attempts"], 2)

    def test_missing_key_fails_without_request(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("src.ingest.credentials._windows_user_environment", return_value=None),
            self.assertRaises(MissingApiKeyError),
        ):
            fetch_quickstats(NassYieldQuery(), session=FakeSession(FakeResponse({"data": []})))

    def test_fetch_supports_injected_session_and_normalization(self) -> None:
        session = FakeSession(FakeResponse({"data": [fixture_row("1,234.5")]}))
        payload = fetch_quickstats(NassYieldQuery(), api_key="fake-key", session=session)
        rows = normalize_yield_rows(payload["data"], NassYieldQuery())
        self.assertEqual(len(session.calls), 1)
        self.assertEqual(rows[0]["county_fips"], "19001")
        self.assertEqual(rows[0]["asd_code"], "70")
        self.assertEqual(rows[0]["asd_desc"], "SOUTHWEST")
        self.assertEqual(rows[0]["value"], 1234.5)
        report = summarize_rows(rows, NassYieldQuery(start_year=2024, end_year=2024))
        self.assertEqual(report["county_count"], 1)
        self.assertEqual(report["missing_years"], [])

    def test_live_requests_session_ignores_system_proxy(self) -> None:
        class RecordingSession(FakeSession):
            def __init__(self) -> None:
                super().__init__(FakeResponse({"data": [fixture_row()]}))
                self.trust_env = True

        session = RecordingSession()
        with patch("requests.Session", return_value=session):
            fetch_quickstats(NassYieldQuery(), api_key="fake-key")
        self.assertFalse(session.trust_env)

    def test_suppression_codes_become_missing(self) -> None:
        for code in ("(D)", "(Z)", "", "--"):
            self.assertIsNone(parse_nass_value(code))

    def test_http_error_redacts_key(self) -> None:
        session = FakeSession(FakeResponse({}, status_code=403, text="bad fake-key"))
        with self.assertRaises(NassApiError) as context:
            fetch_quickstats(NassYieldQuery(), api_key="fake-key", session=session)
        self.assertNotIn("fake-key", str(context.exception))
        self.assertIn("<REDACTED>", str(context.exception))

    def test_transport_error_redacts_key(self) -> None:
        with self.assertRaises(NassApiError) as context:
            fetch_quickstats(
                NassYieldQuery(),
                api_key="fake-key",
                session=RaisingSession(),
                retry_delays=(),
            )
        self.assertNotIn("fake-key", str(context.exception))
        self.assertIn("<REDACTED>", str(context.exception))

    def test_response_scope_rejects_any_target_identity_mismatch(self) -> None:
        query = NassYieldQuery(start_year=2024, end_year=2024)
        passing = audit_response_scope([fixture_row()], query)
        self.assertEqual(passing["status"], "PASS")

        mismatched = fixture_row()
        mismatched["util_practice_desc"] = "SILAGE"
        failing = audit_response_scope([mismatched], query)
        self.assertEqual(failing["status"], "FAIL")
        self.assertEqual(failing["mismatch_rows"][0]["mismatches"], ["util_practice_desc"])
        self.assertEqual(normalize_yield_rows([mismatched], query), [])

    def test_response_scope_reports_malformed_rows_instead_of_crashing(self) -> None:
        query = NassYieldQuery(start_year=2024, end_year=2024)
        report = audit_response_scope([{"year": "not-a-year"}], query)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["mismatch_rows"][0]["mismatches"], ["normalization_error"])
        self.assertEqual(normalize_yield_rows([{"year": "not-a-year"}], query), [])

    def test_county_year_contract_allows_explicit_partial_panel_gaps(self) -> None:
        query = NassYieldQuery(start_year=2023, end_year=2024)
        adair_2023 = fixture_row()
        adair_2023["year"] = "2023"
        adams_2024 = fixture_row("(D)")
        adams_2024.update(
            {"county_code": "003", "county_ansi": "003", "county_name": "ADAMS"}
        )
        rows = normalize_yield_rows([adair_2023, fixture_row(), adams_2024], query)
        report = county_year_contract(
            rows,
            query,
            expected_counties=["19001", "19003"],
        )
        self.assertEqual(report["identity_status"], "PASS")
        self.assertEqual(report["structural_coverage_status"], "PASS")
        self.assertEqual(report["completeness_status"], "PASS_WITH_GAPS")
        self.assertEqual(report["missing_county_year_count"], 1)
        self.assertEqual(report["missing_value_count"], 1)

    def test_county_year_contract_rejects_duplicates_and_unexpected_counties(self) -> None:
        query = NassYieldQuery(start_year=2024, end_year=2024)
        unexpected = fixture_row()
        unexpected.update(
            {"county_code": "005", "county_ansi": "005", "county_name": "ALLAMAKEE"}
        )
        rows = normalize_yield_rows([fixture_row(), fixture_row(), unexpected], query)
        report = county_year_contract(rows, query, expected_counties=["19001"])
        self.assertEqual(report["identity_status"], "FAIL")
        self.assertEqual(report["duplicate_county_year_count"], 1)
        self.assertEqual(report["unexpected_counties"], ["19005"])

    def test_county_partition_excludes_only_recognized_usda_aggregates(self) -> None:
        query = NassYieldQuery(start_year=2024, end_year=2024)
        aggregate = fixture_row()
        aggregate.update(
            {
                "county_code": "998",
                "county_ansi": "",
                "county_name": "OTHER (COMBINED) COUNTIES",
            }
        )
        rows = normalize_yield_rows([fixture_row(), aggregate], query)
        target, report = partition_target_county_rows(rows, ["19001"])
        self.assertEqual([row["county_fips"] for row in target], ["19001"])
        self.assertEqual(report["status"], "PASS_WITH_EXCLUSIONS")
        self.assertEqual(report["excluded_row_count"], 1)
        self.assertEqual(report["unexpected_row_count"], 0)

    def test_county_partition_retains_unexpected_real_county_to_fail_closed(self) -> None:
        query = NassYieldQuery(start_year=2024, end_year=2024)
        unexpected = fixture_row()
        unexpected.update(
            {"county_code": "005", "county_ansi": "005", "county_name": "ALLAMAKEE"}
        )
        rows = normalize_yield_rows([fixture_row(), unexpected], query)
        target, report = partition_target_county_rows(rows, ["19001"])
        self.assertEqual({row["county_fips"] for row in target}, {"19001", "19005"})
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["unexpected_row_count"], 1)

    def test_live_gate_treats_gaps_as_advisory_but_hard_checks_as_mandatory(self) -> None:
        response_scope = {"status": "PASS"}
        county_year = {
            "identity_status": "PASS",
            "structural_coverage_status": "PASS",
            "completeness_status": "PASS_WITH_GAPS",
        }
        passing = evaluate_live_gate(response_scope, county_year, {"status": "PASS"})
        self.assertEqual(passing["status"], "PASS")
        self.assertEqual(passing["completeness_status"], "PASS_WITH_GAPS")
        self.assertTrue(passing["advisories"])

        failing = evaluate_live_gate({"status": "FAIL"}, county_year, {"status": "PASS"})
        self.assertEqual(failing["status"], "FAIL")
        self.assertEqual(failing["hard_failures"], ["response_scope"])

    def test_exact_year_gate_allows_missing_counties_as_explicit_advisory(self) -> None:
        query = NassYieldQuery(start_year=2024, end_year=2024)
        rows = normalize_yield_rows([fixture_row()], query)
        county_year = county_year_contract(
            rows,
            query,
            expected_counties=["19001", "19003"],
        )
        mapping = [
            {
                "county_fips": "19001",
                "quickstats_asd_code_expected": "70",
                "crd_name": "Southwest",
            },
            {
                "county_fips": "19003",
                "quickstats_asd_code_expected": "80",
                "crd_name": "West Central",
            },
        ]
        district = crosscheck_crd_rows(rows, mapping, require_all_expected=False)
        gate = evaluate_live_gate(
            {"status": "PASS"},
            county_year,
            district,
            require_structural_coverage=False,
        )
        self.assertEqual(county_year["structural_coverage_status"], "FAIL")
        self.assertEqual(district["status"], "PASS")
        self.assertEqual(district["coverage_status"], "PASS_WITH_GAPS")
        self.assertEqual(gate["status"], "PASS")
        self.assertEqual(gate["hard_checks"]["structural_coverage"], "ADVISORY_ONLY")
        self.assertTrue(gate["advisories"])

    def test_live_report_records_raw_provenance_without_key(self) -> None:
        query = NassYieldQuery(start_year=2024, end_year=2024)
        rows = normalize_yield_rows([fixture_row()], query)
        accessed_at = "2026-08-12T01:02:03+00:00"
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
            raw_path = Path(temp_dir) / "usda_raw.json"
            immutable_write_json(
                raw_path,
                {
                    "retrieved_at": accessed_at,
                    "endpoint": "https://example.invalid",
                    "query": {"key": "<REDACTED>"},
                    "response": {"data": [fixture_row()]},
                },
            )
            report = build_live_report(
                rows,
                query,
                raw_path=raw_path,
                accessed_at=accessed_at,
            )
            expected_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest().upper()

        self.assertEqual(report["accessed_at"], accessed_at)
        self.assertEqual(report["raw_file"]["sha256"], expected_hash)
        self.assertEqual(report["source"]["product"], "Quick Stats")
        self.assertEqual(report["source"]["query"]["key"], "<REDACTED>")
        self.assertNotIn("fake-key", str(report))

    def test_crd_crosscheck_accepts_normalized_live_fields(self) -> None:
        query = NassYieldQuery(start_year=2024, end_year=2024)
        rows = normalize_yield_rows([fixture_row()], query)
        mapping = [{"county_fips": "19001", "quickstats_asd_code_expected": "70", "crd_name": "Southwest"}]
        report = crosscheck_crd_rows(rows, mapping)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["observed_county_count"], 1)

    def test_crd_crosscheck_exposes_code_mismatch(self) -> None:
        query = NassYieldQuery(start_year=2024, end_year=2024)
        rows = normalize_yield_rows([fixture_row()], query)
        mapping = [{"county_fips": "19001", "quickstats_asd_code_expected": "10", "crd_name": "Northwest"}]
        report = crosscheck_crd_rows(rows, mapping)
        self.assertEqual(report["status"], "FAIL")
        self.assertTrue(any(item["reason"] == "asd_code_mismatch" for item in report["mismatches"]))

    def test_main_writes_all_live_gate_sections(self) -> None:
        aggregate = fixture_row()
        aggregate.update(
            {
                "county_code": "998",
                "county_ansi": "",
                "county_name": "OTHER COUNTIES",
            }
        )
        payload = {
            "data": [fixture_row(), aggregate],
            "request_strategy": "exact_year_requests",
            "request_count": 1,
            "requests": [],
        }
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temp_dir:
            temp_root = Path(temp_dir)
            raw_path = temp_root / "raw.json"
            report_path = temp_root / "report.json"
            mapping_path = temp_root / "mapping.csv"
            mapping_path.write_text(
                "county_fips,quickstats_asd_code_expected,crd_name\n"
                "19001,70,Southwest\n",
                encoding="utf-8",
            )
            argv = [
                "usda_nass.py",
                "--state",
                "IA",
                "--start-year",
                "2024",
                "--end-year",
                "2024",
                "--output",
                str(raw_path),
                "--report",
                str(report_path),
                "--crd-mapping",
                str(mapping_path),
            ]
            with patch(
                "src.ingest.usda_nass.fetch_quickstats_by_year",
                return_value=payload,
            ), patch("sys.argv", argv):
                main()
            report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual(report["response_scope"]["status"], "PASS")
        self.assertEqual(report["row_count"], 1)
        self.assertEqual(report["county_partition"]["status"], "PASS_WITH_EXCLUSIONS")
        self.assertEqual(report["county_partition"]["excluded_row_count"], 1)
        self.assertEqual(report["county_year_contract"]["identity_status"], "PASS")
        self.assertEqual(report["county_year_contract"]["structural_coverage_status"], "PASS")
        self.assertEqual(report["crd_crosscheck"]["status"], "PASS")
        self.assertEqual(report["live_gate"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
