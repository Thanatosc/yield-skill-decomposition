"""Build immutable Iowa county representative-point Daymet coverage.

The county coordinates are Census Gazetteer internal representative points.  They
are deliberately kept separate from an eventual area-weighted county weather
product: this Phase 0 artifact only proves that the county-level weather pipe can
be reproduced and audited.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GAZETTEER_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "reference"
    / "census_2024_iowa_county_gazetteer.txt"
)
CRD_PATH = PROJECT_ROOT / "configs" / "iowa_county_crd_v2023.csv"
POINTS_PATH = PROJECT_ROOT / "configs" / "iowa_county_daymet_points_v2024.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "weather" / "daymet_iowa_counties_v4r1"
REPORT_PATH = PROJECT_ROOT / "results" / "phase0" / "data" / "iowa_daymet_coverage_report.json"

DAYMET_ENDPOINT = "https://daymet.ornl.gov/single-pixel/api/data"
DAYMET_VARIABLES = ("dayl", "prcp", "srad", "swe", "tmax", "tmin", "vp")
DAYMET_DOI = "10.3334/ORNLDAAC/2129"
CENSUS_GAZETTEER_URL = (
    "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/"
    "2024_Gazetteer/2024_gaz_counties_19.txt"
)
USDA_CRD_SOURCE_URL = (
    "https://www.nass.usda.gov/Statistics_by_State/Iowa/Publications/"
    "Crop_Report/IA_Ag_Districts_Map.pdf"
)
DEFAULT_START_YEAR = 2000
DEFAULT_END_YEAR = 2024
EXPECTED_COUNTY_COUNT = 99


class DaymetCoverageError(ValueError):
    """Raised when a county point or Daymet response fails a hard gate."""


class HttpResponse(Protocol):
    status_code: int
    content: bytes
    text: str


class HttpSession(Protocol):
    def get(self, url: str, *, timeout: float) -> HttpResponse: ...


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest().upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _inside_project(path: Path) -> Path:
    """Resolve a path and reject any write target outside the project root."""

    resolved = path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"write target is outside project root: {resolved}") from exc
    return resolved


def _county_name(raw_name: str) -> str:
    name = " ".join(raw_name.strip().split())
    suffix = " County"
    return name.removesuffix(suffix)


def read_census_gazetteer(path: Path = GAZETTEER_PATH) -> list[dict[str, Any]]:
    """Read and validate the official Iowa county Gazetteer rows."""

    if not path.exists():
        raise FileNotFoundError(f"missing Census Gazetteer: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        try:
            header = [cell.strip() for cell in next(reader)]
        except StopIteration as exc:
            raise DaymetCoverageError("Census Gazetteer is empty") from exc
        required = {"USPS", "GEOID", "ANSICODE", "NAME", "INTPTLAT", "INTPTLONG"}
        missing = required - set(header)
        if missing:
            raise DaymetCoverageError(f"Census Gazetteer missing columns: {sorted(missing)}")

        rows: list[dict[str, Any]] = []
        for raw in reader:
            if not raw or not any(cell.strip() for cell in raw):
                continue
            if len(raw) < len(header):
                raise DaymetCoverageError(
                    f"Census Gazetteer row has {len(raw)} fields; expected {len(header)}"
                )
            item = {header[index]: raw[index].strip() for index in range(len(header))}
            if item.get("USPS", "").upper() != "IA":
                continue
            geoid = item.get("GEOID", "")
            if len(geoid) != 5 or not geoid.isdigit() or not geoid.startswith("19"):
                raise DaymetCoverageError(f"invalid Iowa county GEOID: {geoid!r}")
            try:
                latitude = float(item["INTPTLAT"])
                longitude = float(item["INTPTLONG"])
            except (TypeError, ValueError) as exc:
                raise DaymetCoverageError(f"invalid coordinates for {geoid}") from exc
            if not (math.isfinite(latitude) and math.isfinite(longitude)):
                raise DaymetCoverageError(f"non-finite coordinates for {geoid}")
            if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
                raise DaymetCoverageError(f"coordinates out of range for {geoid}")
            rows.append(
                {
                    "county_fips": geoid,
                    "county_name": _county_name(item["NAME"]),
                    "ansi_code": item.get("ANSICODE", ""),
                    "latitude": latitude,
                    "longitude": longitude,
                }
            )

    rows.sort(key=lambda row: row["county_fips"])
    if len(rows) != EXPECTED_COUNTY_COUNT:
        raise DaymetCoverageError(
            f"expected {EXPECTED_COUNTY_COUNT} Iowa counties, found {len(rows)}"
        )
    if len({row["county_fips"] for row in rows}) != len(rows):
        raise DaymetCoverageError("Census Gazetteer contains duplicate Iowa county GEOIDs")
    return rows


def read_crd_mapping(path: Path = CRD_PATH) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"missing CRD mapping: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_COUNTY_COUNT:
        raise DaymetCoverageError(f"expected 99 CRD rows, found {len(rows)}")
    mapping: dict[str, dict[str, str]] = {}
    for row in rows:
        fips = str(row.get("county_fips") or "").strip()
        if not fips or fips in mapping:
            raise DaymetCoverageError(f"invalid or duplicate CRD county_fips: {fips!r}")
        if not row.get("crd_abbr"):
            raise DaymetCoverageError(f"missing CRD abbreviation for {fips}")
        mapping[fips] = {key: str(value or "") for key, value in row.items()}
    return mapping


def build_county_points(
    gazetteer_rows: Iterable[Mapping[str, Any]],
    crd_mapping: Mapping[str, Mapping[str, str]],
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for gazetteer in gazetteer_rows:
        fips = str(gazetteer["county_fips"])
        crd = crd_mapping.get(fips)
        if crd is None:
            raise DaymetCoverageError(f"county {fips} has no CRD mapping")
        points.append(
            {
                "county_fips": fips,
                "county_name": str(gazetteer["county_name"]),
                "latitude": float(gazetteer["latitude"]),
                "longitude": float(gazetteer["longitude"]),
                "ansi_code": str(gazetteer.get("ansi_code") or ""),
                "crd_abbr": str(crd.get("crd_abbr") or ""),
                "crd_number": int(crd["crd_number"]),
                "crd_name": str(crd.get("crd_name") or ""),
            }
        )
    if len(points) != EXPECTED_COUNTY_COUNT:
        raise DaymetCoverageError(f"expected 99 joined county points, found {len(points)}")
    if len({point["county_fips"] for point in points}) != len(points):
        raise DaymetCoverageError("joined county points contain duplicate county_fips")
    return sorted(points, key=lambda point: point["county_fips"])


def _render_points_csv(points: Iterable[Mapping[str, Any]]) -> str:
    fields = (
        "county_fips",
        "county_name",
        "latitude",
        "longitude",
        "ansi_code",
        "crd_abbr",
        "crd_number",
        "crd_name",
    )
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows({field: point[field] for field in fields} for point in points)
    return buffer.getvalue()


def write_derived_points(path: Path, points: Iterable[Mapping[str, Any]]) -> None:
    """Write a derived points file without silently changing an existing one."""

    target = _inside_project(path)
    rendered = _render_points_csv(points)
    if target.exists():
        existing = target.read_text(encoding="utf-8")
        if existing != rendered:
            raise FileExistsError(f"derived points file differs; refusing overwrite: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding="utf-8")


def _coordinate_text(value: float) -> str:
    rendered = f"{value:.6f}".rstrip("0").rstrip(".")
    return rendered if rendered not in {"-0", ""} else "0"


def build_daymet_url(
    latitude: float,
    longitude: float,
    start_year: int = DEFAULT_START_YEAR,
    end_year: int = DEFAULT_END_YEAR,
) -> str:
    if start_year > end_year:
        raise ValueError("start_year must not exceed end_year")
    params = {
        "lat": _coordinate_text(latitude),
        "lon": _coordinate_text(longitude),
        "vars": ",".join(DAYMET_VARIABLES),
        "start": f"{start_year:04d}-01-01",
        "end": f"{end_year:04d}-12-31",
        "format": "json",
    }
    return f"{DAYMET_ENDPOINT}?{urlencode(params)}"


def expected_year_counts(start_year: int, end_year: int) -> dict[str, int]:
    # Daymet's single-pixel product uses a 365-day no-leap-day calendar: leap
    # day is omitted and yday is always 1..365, including Gregorian leap years.
    return {
        str(year): 365
        for year in range(start_year, end_year + 1)
    }


def validate_daymet_payload(
    payload: Mapping[str, Any],
    *,
    latitude: float,
    longitude: float,
    start_year: int,
    end_year: int,
) -> dict[str, Any]:
    # Import here so the script can still parse Gazetteer metadata in a minimal
    # environment that has not installed the full project dependencies.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.ingest.daymet import parse_daymet_payload

    point = parse_daymet_payload(payload)
    if abs(point.location[0] - latitude) > 1e-3 or abs(point.location[1] - longitude) > 1e-3:
        raise DaymetCoverageError(
            "Daymet response location differs from requested point: "
            f"requested=({latitude}, {longitude}), returned={point.location}"
        )
    if DAYMET_DOI not in point.citation:
        raise DaymetCoverageError("Daymet response citation does not identify Version 4 R1")

    counts = {
        str(year): sum(1 for value in point.columns["year"] if value == year)
        for year in range(start_year, end_year + 1)
    }
    expected = expected_year_counts(start_year, end_year)
    if counts != expected:
        raise DaymetCoverageError(f"unexpected Daymet year counts: expected={expected}, got={counts}")
    expected_rows = sum(expected.values())
    if point.row_count != expected_rows:
        raise DaymetCoverageError(
            f"unexpected Daymet row count: expected={expected_rows}, got={point.row_count}"
        )
    return {
        "location": {"latitude": point.location[0], "longitude": point.location[1]},
        "tile": point.tile,
        "elevation": point.elevation,
        "lcc": list(point.lcc),
        "citation": point.citation,
        "row_count": point.row_count,
        "years": list(range(start_year, end_year + 1)),
        "counts_by_year": counts,
        "missing_value_counts": {
            name: sum(value is None for value in values)
            for name, values in point.columns.items()
        },
    }


def fetch_daymet(
    url: str,
    *,
    session: HttpSession,
    timeout: float,
) -> tuple[bytes, dict[str, Any]]:
    response = session.get(url, timeout=timeout)
    if response.status_code != 200:
        excerpt = (getattr(response, "text", "") or "")[:500]
        raise DaymetCoverageError(f"Daymet HTTP {response.status_code}: {excerpt}")
    raw = bytes(response.content)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DaymetCoverageError("Daymet response is not UTF-8 JSON") from exc
    if not isinstance(payload, Mapping):
        raise DaymetCoverageError("Daymet response JSON must be an object")
    return raw, dict(payload)


def immutable_write_bytes(path: Path, content: bytes) -> bool:
    """Write a raw response once; return whether an existing identical file was reused."""

    target = _inside_project(path)
    if target.exists():
        existing = target.read_bytes()
        if existing != content:
            raise FileExistsError(f"raw file exists with different bytes; refusing overwrite: {target}")
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return False


def _load_requests_session() -> HttpSession:
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("requests is required for Daymet downloads; install project dependencies") from exc
    return requests.Session()


def download_coverage(
    points: list[dict[str, Any]],
    *,
    start_year: int,
    end_year: int,
    timeout: float,
    sleep_seconds: float,
    limit: int | None = None,
    session: HttpSession | None = None,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    selected = points[:limit] if limit is not None else points
    if not selected:
        raise ValueError("no county points selected")
    if session is None:
        session = _load_requests_session()

    run_started = datetime.now(UTC).isoformat()
    results: list[dict[str, Any]] = []
    for index, point in enumerate(selected, start=1):
        fips = str(point["county_fips"])
        url = build_daymet_url(float(point["latitude"]), float(point["longitude"]), start_year, end_year)
        target = RAW_DIR / f"county_{fips}.json"
        item: dict[str, Any] = {
            "county_fips": fips,
            "county_name": point["county_name"],
            "crd_abbr": point["crd_abbr"],
            "latitude": point["latitude"],
            "longitude": point["longitude"],
            "url": url,
            "validated_at": datetime.now(UTC).isoformat(),
            "path": str(target.relative_to(PROJECT_ROOT)),
        }
        try:
            used_local = reuse_existing and target.exists()
            if used_local:
                raw = target.read_bytes()
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, Mapping):
                    raise DaymetCoverageError("existing Daymet raw JSON must be an object")
                accessed_at = datetime.fromtimestamp(target.stat().st_mtime, UTC).isoformat()
            else:
                accessed_at = datetime.now(UTC).isoformat()
                raw, payload = fetch_daymet(url, session=session, timeout=timeout)
            validation = validate_daymet_payload(
                payload,
                latitude=float(point["latitude"]),
                longitude=float(point["longitude"]),
                start_year=start_year,
                end_year=end_year,
            )
            if used_local:
                status = "PASS_REUSED"
            else:
                status = "PASS_REUSED" if immutable_write_bytes(target, raw) else "PASS"
            item.update(
                {
                    "status": status,
                    "accessed_at": accessed_at,
                    "size_bytes": len(raw),
                    "sha256": sha256_bytes(raw),
                    "validation": validation,
                }
            )
        except Exception as exc:  # noqa: BLE001 - retain successes and audit any failure
            item.update({"status": "FAILED", "error_type": type(exc).__name__, "error": str(exc)})
        results.append(item)
        print(f"[{index}/{len(selected)}] {fips} {item['status']}", flush=True)
        if sleep_seconds > 0 and index < len(selected):
            time.sleep(sleep_seconds)

    passed = sum(item["status"].startswith("PASS") for item in results)
    failed = len(results) - passed
    complete_request = limit is None and len(selected) == EXPECTED_COUNTY_COUNT
    status = "PASS" if complete_request and failed == 0 else ("PARTIAL_SMOKE" if limit else "INCOMPLETE")
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "run_started_at": run_started,
        "status": status,
        "requested_years": {"start": start_year, "end": end_year},
        "requested_county_count": len(selected),
        "expected_full_county_count": EXPECTED_COUNTY_COUNT,
        "passed_county_count": passed,
        "failed_county_count": failed,
        "source": {
            "provider": "NASA ORNL DAAC Daymet",
            "product": "Daymet Version 4 R1 single-pixel extraction",
            "endpoint": DAYMET_ENDPOINT,
            "doi": DAYMET_DOI,
            "variables": list(DAYMET_VARIABLES),
            "coordinate_semantics": "Census 2024 county internal representative point; not area-weighted weather",
            "calendar_semantics": "Daymet single-pixel responses expose yday 1..365 and omit leap day",
        },
        "reference_inputs": {
            "gazetteer": str(GAZETTEER_PATH.relative_to(PROJECT_ROOT)),
            "gazetteer_url": CENSUS_GAZETTEER_URL,
            "gazetteer_size_bytes": GAZETTEER_PATH.stat().st_size,
            "gazetteer_sha256": sha256_file(GAZETTEER_PATH),
            "crd_mapping": str(CRD_PATH.relative_to(PROJECT_ROOT)),
            "crd_source_url": USDA_CRD_SOURCE_URL,
            "crd_mapping_size_bytes": CRD_PATH.stat().st_size,
            "crd_mapping_sha256": sha256_file(CRD_PATH),
            "points_csv": str(POINTS_PATH.relative_to(PROJECT_ROOT)),
        },
        "coverage": results,
    }


def write_report(report: Mapping[str, Any], path: Path = REPORT_PATH) -> None:
    target = _inside_project(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    parser.add_argument("--limit", type=int, help="download only the first N counties (smoke test)")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.2)
    parser.add_argument(
        "--refetch-existing",
        action="store_true",
        help="request existing counties again and verify byte identity instead of local reuse",
    )
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("--start-year must not exceed --end-year")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    gazetteer = read_census_gazetteer()
    crd = read_crd_mapping()
    points = build_county_points(gazetteer, crd)
    write_derived_points(POINTS_PATH, points)
    report = download_coverage(
        points,
        start_year=args.start_year,
        end_year=args.end_year,
        timeout=args.timeout,
        sleep_seconds=args.sleep_seconds,
        limit=args.limit,
        reuse_existing=not args.refetch_existing,
    )
    write_report(report)
    print(f"wrote {POINTS_PATH}")
    print(f"wrote {REPORT_PATH}")
    if report["failed_county_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
