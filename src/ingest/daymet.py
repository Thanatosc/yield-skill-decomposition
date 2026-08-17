"""Validation and reporting for Daymet single-pixel JSON responses."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RAW_TO_CANONICAL = {
    "year": "year",
    "yday": "yday",
    "dayl (s)": "dayl",
    "prcp (mm/day)": "prcp",
    "srad (W/m^2)": "srad",
    "swe (kg/m^2)": "swe",
    "tmax (deg c)": "tmax",
    "tmin (deg c)": "tmin",
    "vp (Pa)": "vp",
}

UNITS = {
    "year": "year",
    "yday": "day_of_year",
    "dayl": "s",
    "prcp": "mm/day",
    "srad": "W/m^2",
    "swe": "kg/m^2",
    "tmax": "deg C",
    "tmin": "deg C",
    "vp": "Pa",
}


class DaymetSchemaError(ValueError):
    """Raised when a Daymet response does not satisfy the expected point schema."""


@dataclass(frozen=True)
class DaymetPoint:
    location: tuple[float, float]
    tile: str
    elevation: str
    lcc: tuple[float, float]
    citation: str
    columns: dict[str, tuple[float | int | None, ...]]
    raw_fields: dict[str, str]

    @property
    def row_count(self) -> int:
        return len(self.columns["year"])

    def records(self) -> Iterator[dict[str, float | int | None]]:
        names = tuple(self.columns)
        for index in range(self.row_count):
            yield {name: self.columns[name][index] for name in names}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _numeric_pair(value: object, field: str) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise DaymetSchemaError(f"{field} must be a two-element numeric sequence")
    try:
        return float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise DaymetSchemaError(f"{field} must contain numeric values") from exc


def _normalize_scalar(value: object, field: str) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DaymetSchemaError(f"{field} contains a non-numeric value: {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise DaymetSchemaError(f"{field} contains a non-finite value: {value!r}")
    if field in {"year", "yday"}:
        if not number.is_integer():
            raise DaymetSchemaError(f"{field} must contain integer-like values")
        return int(number)
    return number


def parse_daymet_payload(payload: Mapping[str, Any]) -> DaymetPoint:
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise DaymetSchemaError("top-level 'data' must be an object")

    raw_by_canonical: dict[str, str] = {}
    for raw_name, canonical_name in RAW_TO_CANONICAL.items():
        if raw_name in data:
            raw_by_canonical[canonical_name] = raw_name
        elif canonical_name in data:
            # Accept already-normalized fixtures while retaining strict canonical fields.
            raw_by_canonical[canonical_name] = canonical_name
        else:
            raise DaymetSchemaError(f"missing Daymet field: {raw_name}")

    columns: dict[str, tuple[float | int | None, ...]] = {}
    lengths: set[int] = set()
    for canonical_name in RAW_TO_CANONICAL.values():
        raw_name = raw_by_canonical[canonical_name]
        values = data[raw_name]
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise DaymetSchemaError(f"{raw_name} must be an array")
        normalized = tuple(_normalize_scalar(value, canonical_name) for value in values)
        columns[canonical_name] = normalized
        lengths.add(len(normalized))

    if lengths == {0}:
        raise DaymetSchemaError("Daymet response contains no observations")
    if len(lengths) != 1:
        raise DaymetSchemaError(f"Daymet columns have inconsistent lengths: {sorted(lengths)}")

    seen: set[tuple[int, int]] = set()
    for year, yday in zip(columns["year"], columns["yday"], strict=True):
        if year is None or yday is None:
            raise DaymetSchemaError("year and yday cannot be missing")
        if not 1 <= int(yday) <= 366:
            raise DaymetSchemaError(f"yday out of range: {yday}")
        key = (int(year), int(yday))
        if key in seen:
            raise DaymetSchemaError(f"duplicate year/yday observation: {key}")
        seen.add(key)

    return DaymetPoint(
        location=_numeric_pair(payload.get("loc"), "loc"),
        tile=str(payload.get("Tile") or ""),
        elevation=str(payload.get("Elevation") or ""),
        lcc=_numeric_pair(payload.get("LCC"), "LCC"),
        citation=str(payload.get("citation") or ""),
        columns=columns,
        raw_fields=raw_by_canonical,
    )


def load_daymet_point(path: Path) -> DaymetPoint:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise DaymetSchemaError("top-level JSON value must be an object")
    return parse_daymet_payload(payload)


def _column_summary(values: tuple[float | int | None, ...], unit: str) -> dict[str, Any]:
    observed = [float(value) for value in values if value is not None]
    return {
        "unit": unit,
        "count": len(values),
        "missing": len(values) - len(observed),
        "minimum": min(observed) if observed else None,
        "maximum": max(observed) if observed else None,
    }


def build_schema_report(path: Path) -> dict[str, Any]:
    point = load_daymet_point(path)
    years = sorted({int(value) for value in point.columns["year"] if value is not None})
    counts_by_year = {
        str(year): sum(1 for value in point.columns["year"] if value == year) for year in years
    }
    return {
        "source_file": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "schema_status": "PASS",
        "location": {"latitude": point.location[0], "longitude": point.location[1]},
        "tile": point.tile,
        "elevation": point.elevation,
        "lcc": list(point.lcc),
        "citation": point.citation,
        "row_count": point.row_count,
        "years": years,
        "counts_by_year": counts_by_year,
        "day_of_year_min": min(point.columns["yday"]),
        "day_of_year_max": max(point.columns["yday"]),
        "raw_to_canonical_fields": {
            raw_name: canonical_name for canonical_name, raw_name in point.raw_fields.items()
        },
        "columns": {
            name: _column_summary(values, UNITS[name]) for name, values in point.columns.items()
        },
    }


def report_markdown(report: Mapping[str, Any]) -> str:
    location = report["location"]
    lines = [
        "# Daymet Iowa 点位样本校验报告",
        "",
        f"- Schema：`{report['schema_status']}`",
        f"- 文件：`{report['source_file']}`",
        f"- SHA-256：`{report['sha256']}`",
        f"- 文件大小：{report['size_bytes']} bytes",
        f"- 点位：{location['latitude']}, {location['longitude']}",
        f"- Tile：`{report['tile']}`；Elevation：`{report['elevation']}`",
        f"- 行数：{report['row_count']}；年份：{', '.join(map(str, report['years']))}",
        f"- 年积日范围：{report['day_of_year_min']}–{report['day_of_year_max']}",
        "",
        "## 字段",
        "",
        "| Canonical | Raw field | Unit | Count | Missing | Min | Max |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    canonical_to_raw = {
        canonical: raw for raw, canonical in report["raw_to_canonical_fields"].items()
    }
    for canonical, summary in report["columns"].items():
        lines.append(
            "| {canonical} | {raw} | {unit} | {count} | {missing} | {minimum} | {maximum} |".format(
                canonical=canonical,
                raw=canonical_to_raw[canonical],
                **summary,
            )
        )
    lines.extend(
        [
            "",
            "结论：该文件是结构完整的 Daymet 单点列式 JSON 样本，可用于接入模块和后续县级聚合管道的 fixture。该点位样本不等同于 Iowa 县级完整气象数据。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    args = parser.parse_args()

    report = build_schema_report(args.input)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(report_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
