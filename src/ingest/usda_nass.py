"""USDA NASS QuickStats query construction, fetching, and row normalization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from src.ingest.credentials import MissingCredentialError, resolve_local_secret

QUICKSTATS_ENDPOINT = "https://quickstats.nass.usda.gov/api/api_GET/"
SUPPRESSED_VALUES = {"", "(D)", "(H)", "(L)", "(NA)", "(S)", "(Z)", "--"}
TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}


class MissingApiKeyError(RuntimeError):
    """Raised when a live QuickStats call is requested without a locally configured key."""


class NassApiError(RuntimeError):
    """Raised when QuickStats returns an unusable response."""


class HttpResponse(Protocol):
    status_code: int
    text: str

    def json(self) -> Any: ...


class HttpSession(Protocol):
    def get(
        self, url: str, *, params: dict[str, str], timeout: float
    ) -> HttpResponse: ...


@dataclass(frozen=True)
class NassYieldQuery:
    state_alpha: str = "IA"
    commodity_desc: str = "CORN"
    start_year: int = 2000
    end_year: int = 2024
    unit_desc: str = "BU / ACRE"
    source_desc: str = "SURVEY"
    sector_desc: str = "CROPS"
    group_desc: str = "FIELD CROPS"
    statisticcat_desc: str = "YIELD"
    agg_level_desc: str = "COUNTY"
    freq_desc: str = "ANNUAL"
    class_desc: str = "ALL CLASSES"
    prodn_practice_desc: str = "ALL PRODUCTION PRACTICES"
    util_practice_desc: str = "GRAIN"
    domain_desc: str = "TOTAL"
    domaincat_desc: str = "NOT SPECIFIED"
    reference_period_desc: str = "YEAR"
    short_desc: str = "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE"

    def __post_init__(self) -> None:
        if self.start_year > self.end_year:
            raise ValueError("start_year must not exceed end_year")
        if not re.fullmatch(r"[A-Za-z]{2}", self.state_alpha):
            raise ValueError("state_alpha must contain two letters")


def resolve_api_key(api_key: str | None = None) -> str:
    if api_key and api_key.strip():
        return api_key.strip()
    try:
        key = resolve_local_secret("USDA_NASS_API_KEY")
    except MissingCredentialError:
        raise MissingApiKeyError(
            "USDA_NASS_API_KEY is not configured. Set it locally before a live run; "
            "do not paste the key into chat or commit it to the repository."
        ) from None
    return key


def yield_query_for_crop(
    state_alpha: str,
    crop: str,
    *,
    start_year: int,
    end_year: int,
) -> NassYieldQuery:
    """Return one of the two exact frozen Phase 2 target identities."""

    normalized = " ".join(str(crop).upper().replace("_", " ").split())
    if normalized in {"CORN", "CORN GRAIN"}:
        return NassYieldQuery(
            state_alpha=state_alpha,
            commodity_desc="CORN",
            start_year=start_year,
            end_year=end_year,
            util_practice_desc="GRAIN",
            short_desc="CORN, GRAIN - YIELD, MEASURED IN BU / ACRE",
        )
    if normalized in {"SOYBEAN", "SOYBEANS"}:
        return NassYieldQuery(
            state_alpha=state_alpha,
            commodity_desc="SOYBEANS",
            start_year=start_year,
            end_year=end_year,
            util_practice_desc="ALL UTILIZATION PRACTICES",
            short_desc="SOYBEANS - YIELD, MEASURED IN BU / ACRE",
        )
    raise ValueError(f"unsupported frozen Phase 2 crop: {crop!r}")


def build_query_params(query: NassYieldQuery, api_key: str) -> dict[str, str]:
    return {
        "key": api_key,
        "source_desc": query.source_desc,
        "sector_desc": query.sector_desc,
        "group_desc": query.group_desc,
        "commodity_desc": query.commodity_desc,
        "statisticcat_desc": query.statisticcat_desc,
        "agg_level_desc": query.agg_level_desc,
        "state_alpha": query.state_alpha.upper(),
        "year__GE": str(query.start_year),
        "year__LE": str(query.end_year),
        "freq_desc": query.freq_desc,
        "unit_desc": query.unit_desc,
        "class_desc": query.class_desc,
        "prodn_practice_desc": query.prodn_practice_desc,
        "util_practice_desc": query.util_practice_desc,
        "domain_desc": query.domain_desc,
        "domaincat_desc": query.domaincat_desc,
        "reference_period_desc": query.reference_period_desc,
        "short_desc": query.short_desc,
        "format": "JSON",
    }


def build_exact_year_query_params(
    query: NassYieldQuery,
    api_key: str,
    year: int,
) -> dict[str, str]:
    """Build a QuickStats request with an exact year filter.

    The public service has been observed returning records beyond ``year__LE``
    for an otherwise valid query.  Exact-year requests are therefore used for
    the Phase 0 live gate and independently audited after retrieval.
    """

    if not query.start_year <= year <= query.end_year:
        raise ValueError("year must be within the query interval")
    params = build_query_params(query, api_key)
    params.pop("year__GE")
    params.pop("year__LE")
    params["year"] = str(year)
    return params


def public_query_params(query: NassYieldQuery) -> dict[str, str]:
    return build_query_params(query, api_key="<REDACTED>")


def _request_quickstats_payload(
    session: HttpSession,
    params: dict[str, str],
    *,
    key: str,
    timeout: float,
    label: str,
    retry_delays: Sequence[float],
) -> tuple[dict[str, Any], int]:
    """Fetch one response with bounded retries for transient transport failures."""

    attempts = len(retry_delays) + 1
    last_error = "unknown transient failure"
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(QUICKSTATS_ENDPOINT, params=params, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - credentials must be redacted for all transports
            last_error = re.sub(re.escape(key), "<REDACTED>", str(exc)[:500])
            if attempt < attempts:
                time.sleep(max(0.0, float(retry_delays[attempt - 1])))
                continue
            raise NassApiError(
                f"QuickStats request {label} failed after {attempts} attempts: {last_error}"
            ) from None
        if response.status_code != 200:
            excerpt = re.sub(re.escape(key), "<REDACTED>", response.text[:500])
            if response.status_code in TRANSIENT_HTTP_STATUSES and attempt < attempts:
                last_error = f"HTTP {response.status_code}: {excerpt}"
                time.sleep(max(0.0, float(retry_delays[attempt - 1])))
                continue
            raise NassApiError(f"QuickStats HTTP {response.status_code} {label}: {excerpt}")
        try:
            payload = response.json()
        except Exception as exc:  # noqa: BLE001 - body reads can fail after HTTP 200
            excerpt = re.sub(re.escape(key), "<REDACTED>", str(exc)[:500])
            if attempt < attempts:
                last_error = f"invalid or incomplete JSON: {excerpt}"
                time.sleep(max(0.0, float(retry_delays[attempt - 1])))
                continue
            raise NassApiError(
                f"QuickStats returned invalid JSON {label} after {attempts} attempts: "
                f"{last_error or excerpt}"
            ) from None
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise NassApiError(
                f"QuickStats response {label} is missing a list-valued 'data' field"
            )
        return payload, attempt
    raise AssertionError("unreachable QuickStats retry state")


def fetch_quickstats(
    query: NassYieldQuery,
    *,
    api_key: str | None = None,
    session: HttpSession | None = None,
    timeout: float = 60.0,
    retry_delays: Sequence[float] = (1.0, 3.0),
) -> dict[str, Any]:
    key = resolve_api_key(api_key)
    params = build_query_params(query, key)
    if session is None:
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError(
                "The requests package is required for a live USDA call; install project dependencies."
            ) from exc
        session = requests.Session()
        session.trust_env = False

    payload, _ = _request_quickstats_payload(
        session,
        params,
        key=key,
        timeout=timeout,
        label="failed",
        retry_delays=retry_delays,
    )
    return payload


def fetch_quickstats_by_year(
    query: NassYieldQuery,
    *,
    api_key: str | None = None,
    session: HttpSession | None = None,
    timeout: float = 60.0,
    retry_delays: Sequence[float] = (1.0, 3.0),
) -> dict[str, Any]:
    """Fetch and combine independently filtered exact-year responses."""

    key = resolve_api_key(api_key)
    if session is None:
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError(
                "The requests package is required for a live USDA call; install project dependencies."
            ) from exc
        session = requests.Session()
        session.trust_env = False

    combined_rows: list[dict[str, Any]] = []
    requests_audit: list[dict[str, Any]] = []
    for year in range(query.start_year, query.end_year + 1):
        params = build_exact_year_query_params(query, key, year)
        payload, attempts = _request_quickstats_payload(
            session,
            params,
            key=key,
            timeout=timeout,
            label=f"for {year}",
            retry_delays=retry_delays,
        )
        response_rows = payload["data"]
        returned_years = sorted(
            {
                str(row.get("year"))
                for row in response_rows
                if isinstance(row, dict)
            }
        )
        requests_audit.append(
            {
                "year": year,
                "query": {
                    key_name: ("<REDACTED>" if key_name == "key" else value)
                    for key_name, value in params.items()
                },
                "response_row_count": len(response_rows),
                "returned_years": returned_years,
                "transport_attempts": attempts,
            }
        )
        combined_rows.extend(response_rows)
    return {
        "data": combined_rows,
        "request_strategy": "exact_year_requests",
        "request_count": len(requests_audit),
        "requests": requests_audit,
    }


def parse_nass_value(value: object) -> float | None:
    text = str(value or "").strip()
    if text.upper() in SUPPRESSED_VALUES:
        return None
    cleaned = text.replace(",", "").replace(" ", "")
    try:
        return float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Unrecognized QuickStats numeric value: {text!r}") from exc


def county_fips(row: dict[str, Any]) -> str | None:
    ansi = str(row.get("county_ansi") or "").strip()
    if ansi.isdigit() and len(ansi) == 5:
        return ansi
    state = str(row.get("state_fips_code") or "").strip()
    if ansi.isdigit() and len(ansi) <= 3 and state.isdigit():
        return f"{int(state):02d}{int(ansi):03d}"
    county = str(row.get("county_code") or "").strip()
    if state.isdigit() and county.isdigit():
        return f"{int(state):02d}{int(county):03d}"
    return None


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    raw_value = row.get("Value")
    return {
        "year": int(row["year"]),
        "state_alpha": str(row.get("state_alpha") or ""),
        "state_fips": str(row.get("state_fips_code") or "").zfill(2),
        "county_name": str(row.get("county_name") or ""),
        "county_code": str(row.get("county_code") or "").zfill(3),
        "county_fips": county_fips(row),
        "asd_code": str(row.get("asd_code") or "").zfill(2),
        "asd_desc": str(row.get("asd_desc") or ""),
        "source_desc": str(row.get("source_desc") or ""),
        "sector_desc": str(row.get("sector_desc") or ""),
        "group_desc": str(row.get("group_desc") or ""),
        "commodity_desc": str(row.get("commodity_desc") or ""),
        "class_desc": str(row.get("class_desc") or ""),
        "statisticcat_desc": str(row.get("statisticcat_desc") or ""),
        "agg_level_desc": str(row.get("agg_level_desc") or ""),
        "freq_desc": str(row.get("freq_desc") or ""),
        "short_desc": str(row.get("short_desc") or ""),
        "unit_desc": str(row.get("unit_desc") or ""),
        "prodn_practice_desc": str(row.get("prodn_practice_desc") or ""),
        "util_practice_desc": str(row.get("util_practice_desc") or ""),
        "domain_desc": str(row.get("domain_desc") or ""),
        "domaincat_desc": str(row.get("domaincat_desc") or ""),
        "reference_period_desc": str(row.get("reference_period_desc") or ""),
        "value": parse_nass_value(raw_value),
        "value_raw": str(raw_value or ""),
        "cv_percent": str(row.get("CV (%)") or ""),
    }


def _same_text(observed: object, expected: object) -> bool:
    return " ".join(str(observed or "").upper().split()) == " ".join(
        str(expected or "").upper().split()
    )


def row_scope_mismatches(row: dict[str, Any], query: NassYieldQuery) -> list[str]:
    """Return target-scope fields that do not match the preregistered query."""

    expected = {
        "state_alpha": query.state_alpha,
        "source_desc": query.source_desc,
        "sector_desc": query.sector_desc,
        "group_desc": query.group_desc,
        "commodity_desc": query.commodity_desc,
        "class_desc": query.class_desc,
        "statisticcat_desc": query.statisticcat_desc,
        "agg_level_desc": query.agg_level_desc,
        "freq_desc": query.freq_desc,
        "unit_desc": query.unit_desc,
        "prodn_practice_desc": query.prodn_practice_desc,
        "util_practice_desc": query.util_practice_desc,
        "domain_desc": query.domain_desc,
        "domaincat_desc": query.domaincat_desc,
        "reference_period_desc": query.reference_period_desc,
        "short_desc": query.short_desc,
    }
    mismatches = [field for field, value in expected.items() if not _same_text(row.get(field), value)]
    year = row.get("year")
    if not isinstance(year, int) or not query.start_year <= year <= query.end_year:
        mismatches.append("year")
    return mismatches


def audit_response_scope(rows: list[dict[str, Any]], query: NassYieldQuery) -> dict[str, Any]:
    """Verify that the API honored every exact target filter."""

    mismatch_rows: list[dict[str, Any]] = []
    for index, raw in enumerate(rows):
        if not isinstance(raw, dict):
            mismatch_rows.append({"row_index": index, "mismatches": ["non_object_row"]})
            continue
        try:
            item = normalize_row(raw)
        except (KeyError, TypeError, ValueError) as exc:
            mismatch_rows.append(
                {
                    "row_index": index,
                    "mismatches": ["normalization_error"],
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:500],
                }
            )
            continue
        mismatches = row_scope_mismatches(item, query)
        if mismatches:
            mismatch_rows.append(
                {
                    "row_index": index,
                    "county_fips": item["county_fips"],
                    "year": item["year"],
                    "mismatches": mismatches,
                }
            )
    return {
        "status": "PASS" if not mismatch_rows else "FAIL",
        "response_row_count": len(rows),
        "mismatch_row_count": len(mismatch_rows),
        "mismatch_rows": mismatch_rows[:100],
        "mismatch_rows_truncated": len(mismatch_rows) > 100,
        "target_identity": asdict(query),
    }


def normalize_yield_rows(rows: list[dict[str, Any]], query: NassYieldQuery) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        try:
            item = normalize_row(raw)
        except (KeyError, TypeError, ValueError):
            continue
        if row_scope_mismatches(item, query):
            continue
        normalized.append(item)
    return normalized


def partition_target_county_rows(
    rows: list[dict[str, Any]],
    expected_counties: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Exclude only recognized USDA combined-county aggregates.

    Any other county outside the versioned 99-county target is retained so the
    county-year identity and CRD hard checks fail closed instead of silently
    discarding an unexpected geography.
    """

    expected = set(expected_counties)
    target_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    unexpected_rows: list[dict[str, Any]] = []
    allowed_aggregate_names = {"OTHER (COMBINED) COUNTIES", "OTHER COUNTIES"}
    for row in rows:
        if row.get("county_fips") in expected:
            target_rows.append(row)
            continue
        county_code = str(row.get("county_code") or "").zfill(3)
        county_name = " ".join(str(row.get("county_name") or "").upper().split())
        item = {
            "year": row.get("year"),
            "county_fips": row.get("county_fips"),
            "county_code": county_code,
            "county_name": row.get("county_name"),
            "asd_code": row.get("asd_code"),
            "asd_desc": row.get("asd_desc"),
            "value_raw": row.get("value_raw"),
        }
        if county_code == "998" and county_name in allowed_aggregate_names:
            item["reason"] = "recognized_usda_combined_county_aggregate"
            excluded_rows.append(
                item
            )
            continue
        item["reason"] = "unexpected_county_outside_versioned_target"
        unexpected_rows.append(item)
        target_rows.append(row)
    excluded_identities = sorted(
        {
            (
                str(item.get("county_fips") or ""),
                str(item.get("county_code") or ""),
                str(item.get("county_name") or ""),
            )
            for item in excluded_rows
        }
    )
    return target_rows, {
        "status": (
            "FAIL"
            if unexpected_rows
            else "PASS_WITH_EXCLUSIONS"
            if excluded_rows
            else "PASS"
        ),
        "input_row_count": len(rows),
        "target_row_count": len(target_rows),
        "excluded_row_count": len(excluded_rows),
        "unexpected_row_count": len(unexpected_rows),
        "excluded_identities": [
            {
                "county_fips": fips,
                "county_code": county_code,
                "county_name": county_name,
            }
            for fips, county_code, county_name in excluded_identities
        ],
        "excluded_rows": excluded_rows,
        "unexpected_rows": unexpected_rows,
        "target_definition": "county_fips present in the versioned state county mapping",
        "allowed_exclusion_definition": (
            "county_code 998 with county_name OTHER COUNTIES or OTHER (COMBINED) COUNTIES"
        ),
    }


def duplicate_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["year"],
            row["county_fips"],
            row["short_desc"],
            row["unit_desc"],
            row["prodn_practice_desc"],
            row["util_practice_desc"],
            row["domaincat_desc"],
        )
        keys.setdefault(key, []).append(row)
    return [
        {
            "key": list(key),
            "count": len(group),
            "values": sorted(
                {row["value"] for row in group},
                key=lambda value: (value is None, value),
            ),
        }
        for key, group in keys.items()
        if len(group) > 1
    ]


def county_year_contract(
    rows: list[dict[str, Any]],
    query: NassYieldQuery,
    *,
    expected_counties: list[str] | None = None,
) -> dict[str, Any]:
    """Audit one-record-per-county-year identity and panel coverage."""

    groups: dict[tuple[int, str | None], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["year"], row["county_fips"]), []).append(row)
    duplicates = [
        {
            "year": year,
            "county_fips": fips,
            "count": len(group),
            "values": sorted({row["value"] for row in group}, key=lambda value: (value is None, value)),
        }
        for (year, fips), group in sorted(
            groups.items(),
            key=lambda item: (item[0][0], item[0][1] or ""),
        )
        if len(group) > 1
    ]
    missing_fips_rows = [
        {"year": row["year"], "county_name": row["county_name"], "value_raw": row["value_raw"]}
        for row in rows
        if not row["county_fips"]
    ]
    observed_counties = sorted({row["county_fips"] for row in rows if row["county_fips"]})
    expected = sorted(set(expected_counties or observed_counties))
    unexpected_counties = sorted(set(observed_counties) - set(expected))
    out_of_range_rows = [
        {"year": row["year"], "county_fips": row["county_fips"]}
        for row in rows
        if not query.start_year <= row["year"] <= query.end_year
    ]
    expected_pairs = {
        (year, fips)
        for year in range(query.start_year, query.end_year + 1)
        for fips in expected
    }
    observed_pairs = {(row["year"], row["county_fips"]) for row in rows if row["county_fips"]}
    missing_pairs = sorted(expected_pairs - observed_pairs)
    missing_by_county: dict[str, list[int]] = {}
    missing_by_year: dict[str, list[str]] = {}
    for year, fips in missing_pairs:
        missing_by_county.setdefault(fips, []).append(year)
        missing_by_year.setdefault(str(year), []).append(fips)
    missing_values = [
        {"year": row["year"], "county_fips": row["county_fips"], "value_raw": row["value_raw"]}
        for row in rows
        if row["value"] is None
    ]
    years_present = sorted({row["year"] for row in rows})
    missing_whole_years = [
        year for year in range(query.start_year, query.end_year + 1) if year not in years_present
    ]
    missing_whole_counties = sorted(set(expected) - set(observed_counties))
    identity_status = (
        "PASS"
        if not duplicates
        and not missing_fips_rows
        and not unexpected_counties
        and not out_of_range_rows
        else "FAIL"
    )
    structural_coverage_status = (
        "PASS" if not missing_whole_years and not missing_whole_counties else "FAIL"
    )
    completeness_status = "COMPLETE" if not missing_pairs and not missing_values else "PASS_WITH_GAPS"
    return {
        "identity_status": identity_status,
        "structural_coverage_status": structural_coverage_status,
        "completeness_status": completeness_status,
        "row_count": len(rows),
        "unique_county_year_count": len(observed_pairs),
        "expected_county_count": len(expected),
        "observed_county_count": len(observed_counties),
        "expected_county_year_count": len(expected_pairs),
        "missing_county_year_count": len(missing_pairs),
        "missing_value_count": len(missing_values),
        "duplicate_county_year_count": len(duplicates),
        "missing_fips_row_count": len(missing_fips_rows),
        "unexpected_county_count": len(unexpected_counties),
        "out_of_range_row_count": len(out_of_range_rows),
        "missing_whole_years": missing_whole_years,
        "missing_whole_counties": missing_whole_counties,
        "unexpected_counties": unexpected_counties,
        "missing_years_by_county": missing_by_county,
        "missing_counties_by_year": missing_by_year,
        "missing_values": missing_values,
        "duplicate_county_years": duplicates,
        "missing_fips_rows": missing_fips_rows,
        "out_of_range_rows": out_of_range_rows,
    }


def evaluate_live_gate(
    response_scope: dict[str, Any],
    county_year: dict[str, Any],
    crd_crosscheck: dict[str, Any] | None,
    *,
    require_structural_coverage: bool = True,
) -> dict[str, Any]:
    """Combine USDA live hard checks for either a unit or a full panel.

    Exact-year work units deliberately do not require every mapped county to be
    returned.  QuickStats may omit an unpublished county entirely, and the
    frozen protocol permits observed-target gaps.  Full 25-year panels still
    require every year and every mapped county to appear at least once.
    """

    checks = {
        "response_scope": response_scope.get("status") == "PASS",
        "county_year_identity": county_year.get("identity_status") == "PASS",
        "crd_crosscheck": bool(crd_crosscheck)
        and crd_crosscheck.get("status") == "PASS",
    }
    if require_structural_coverage:
        checks["structural_coverage"] = (
            county_year.get("structural_coverage_status") == "PASS"
        )
    hard_checks = {
        name: "PASS" if passed else "FAIL" for name, passed in checks.items()
    }
    if not require_structural_coverage:
        hard_checks["structural_coverage"] = "ADVISORY_ONLY"
    hard_failures = [name for name, passed in checks.items() if not passed]
    completeness_status = county_year.get("completeness_status", "UNKNOWN")
    advisories: list[str] = []
    if completeness_status == "PASS_WITH_GAPS":
        advisories.append(
            "The observed panel has missing county-years and/or suppressed values; "
            "these gaps are explicit and the panel must not be described as complete."
        )
    if (
        not require_structural_coverage
        and county_year.get("structural_coverage_status") != "PASS"
    ):
        advisories.append(
            "This exact-year work unit omits one or more mapped counties. "
            "The omission is retained as observed-target missingness and will "
            "be re-audited across the consolidated 25-year panel."
        )
    if crd_crosscheck and crd_crosscheck.get("coverage_status") == "PASS_WITH_GAPS":
        advisories.append(
            "ASD identity passed for every observed county, but one or more "
            "mapped counties were absent from this exact-year response."
        )
    return {
        "status": "PASS" if not hard_failures else "FAIL",
        "hard_checks": hard_checks,
        "hard_failures": hard_failures,
        "structural_coverage_required": require_structural_coverage,
        "completeness_status": completeness_status,
        "advisories": advisories,
    }


def summarize_rows(rows: list[dict[str, Any]], query: NassYieldQuery) -> dict[str, Any]:
    years = sorted({row["year"] for row in rows})
    counties = sorted({row["county_fips"] for row in rows if row["county_fips"]})
    return {
        "query": asdict(query),
        "row_count": len(rows),
        "year_min": min(years) if years else None,
        "year_max": max(years) if years else None,
        "years_present": years,
        "missing_years": [
            year for year in range(query.start_year, query.end_year + 1) if year not in years
        ],
        "county_count": len(counties),
        "missing_value_count": sum(row["value"] is None for row in rows),
        "missing_county_fips": sum(not row["county_fips"] for row in rows),
        "duplicate_groups": duplicate_groups(rows),
    }


def crosscheck_crd_rows(
    rows: list[dict[str, Any]],
    mapping_rows: list[dict[str, Any]],
    *,
    require_all_expected: bool = True,
) -> dict[str, Any]:
    """Cross-check live QuickStats county/ASD fields against the versioned map.

    The function reports every mismatch instead of silently coercing it.  ASD
    descriptions are compared case-insensitively after removing punctuation and
    common ``DISTRICT``/``ASD`` suffixes because QuickStats has used both long
    and short labels over time.
    """

    expected: dict[str, dict[str, str]] = {}
    for item in mapping_rows:
        fips = str(item.get("county_fips") or "").strip()
        if not fips or fips in expected:
            raise ValueError(f"invalid or duplicate mapping county_fips: {fips!r}")
        district_name = str(
            item.get("crd_name")
            or item.get("asd_name")
            or item.get("district_name")
            or ""
        ).strip()
        expected[fips] = {
            "asd_code": str(item.get("quickstats_asd_code_expected") or "").zfill(2),
            "crd_name": district_name,
        }

    def normalize_desc(value: str) -> str:
        normalized = re.sub(r"[^A-Z0-9]+", " ", value.upper()).strip()
        normalized = re.sub(r"\b(DISTRICT|ASD|CROP REPORTING)\b", " ", normalized)
        return " ".join(normalized.split())

    mismatches: list[dict[str, Any]] = []
    observed_counties: set[str] = set()
    for row in rows:
        fips = str(row.get("county_fips") or "").strip()
        if not fips:
            mismatches.append({"reason": "missing_county_fips", "row": row})
            continue
        observed_counties.add(fips)
        expected_item = expected.get(fips)
        if expected_item is None:
            mismatches.append({"county_fips": fips, "reason": "county_not_in_versioned_mapping"})
            continue
        actual_code = str(row.get("asd_code") or "").zfill(2)
        if actual_code != expected_item["asd_code"]:
            mismatches.append(
                {
                    "county_fips": fips,
                    "reason": "asd_code_mismatch",
                    "expected": expected_item["asd_code"],
                    "observed": actual_code,
                }
            )
        observed_desc = normalize_desc(str(row.get("asd_desc") or ""))
        expected_desc = normalize_desc(expected_item["crd_name"])
        if observed_desc and expected_desc and observed_desc != expected_desc:
            mismatches.append(
                {
                    "county_fips": fips,
                    "reason": "asd_desc_mismatch",
                    "expected": expected_item["crd_name"],
                    "observed": str(row.get("asd_desc") or ""),
                }
            )

    missing_counties = sorted(set(expected) - observed_counties)
    if require_all_expected:
        for fips in missing_counties:
            mismatches.append(
                {"county_fips": fips, "reason": "county_missing_from_live_rows"}
            )
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "identity_status": "PASS" if not mismatches else "FAIL",
        "coverage_status": "COMPLETE" if not missing_counties else "PASS_WITH_GAPS",
        "all_expected_counties_required": require_all_expected,
        "expected_county_count": len(expected),
        "observed_county_count": len(observed_counties),
        "row_count": len(rows),
        "missing_county_fips": missing_counties,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "mapping_source": "versioned_state_county_agricultural_district_mapping",
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def build_live_report(
    rows: list[dict[str, Any]],
    query: NassYieldQuery,
    *,
    raw_path: Path,
    accessed_at: str,
) -> dict[str, Any]:
    report = summarize_rows(rows, query)
    report.update(
        {
            "accessed_at": accessed_at,
            "source": {
                "provider": "USDA National Agricultural Statistics Service",
                "product": "Quick Stats",
                "endpoint": QUICKSTATS_ENDPOINT,
                "query": public_query_params(query),
            },
            "raw_file": {
                "path": str(raw_path),
                "size_bytes": raw_path.stat().st_size,
                "sha256": sha256_file(raw_path),
            },
        }
    )
    return report


def immutable_write_json(path: Path, payload: Any) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable raw file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="IA")
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--crd-mapping",
        type=Path,
        help="optional versioned Iowa CRD CSV used for county_ansi/asd_code/asd_desc cross-check",
    )
    args = parser.parse_args()

    query = NassYieldQuery(
        state_alpha=args.state,
        start_year=args.start_year,
        end_year=args.end_year,
    )
    payload = fetch_quickstats_by_year(query)
    accessed_at = datetime.now(UTC).isoformat()
    raw_envelope = {
        "retrieved_at": accessed_at,
        "endpoint": QUICKSTATS_ENDPOINT,
        "query": public_query_params(query),
        "response": payload,
    }
    immutable_write_json(args.output, raw_envelope)
    response_scope = audit_response_scope(payload["data"], query)
    rows = normalize_yield_rows(payload["data"], query)
    mapping_rows: list[dict[str, Any]] = []
    if args.crd_mapping:
        with args.crd_mapping.open(encoding="utf-8", newline="") as stream:
            mapping_rows = list(csv.DictReader(stream))
    expected_counties = [
        str(item.get("county_fips") or "").strip()
        for item in mapping_rows
        if str(item.get("county_fips") or "").strip()
    ]
    if expected_counties:
        rows, county_partition = partition_target_county_rows(rows, expected_counties)
    else:
        county_partition = {
            "status": "NOT_RUN",
            "reason": "--crd-mapping is required to identify the target entity counties",
        }
    report = build_live_report(
        rows,
        query,
        raw_path=args.output,
        accessed_at=accessed_at,
    )
    report["source"]["request_strategy"] = payload.get("request_strategy")
    report["source"]["request_count"] = payload.get("request_count")
    county_year = county_year_contract(
        rows,
        query,
        expected_counties=expected_counties or None,
    )
    crd_crosscheck = crosscheck_crd_rows(rows, mapping_rows) if mapping_rows else None
    report["response_scope"] = response_scope
    report["county_partition"] = county_partition
    report["county_year_contract"] = county_year
    report["crd_crosscheck"] = crd_crosscheck or {
        "status": "NOT_RUN",
        "reason": "--crd-mapping is required for the Phase 0 live gate",
    }
    report["live_gate"] = evaluate_live_gate(
        response_scope,
        county_year,
        crd_crosscheck,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"wrote {args.report}")
    if report["live_gate"]["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
