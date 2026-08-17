"""Atomic Daymet county-daily artifacts and frozen Phase 2 weather features."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DAYMET_DAYS_PER_YEAR = 365
PRIMARY_VARIABLES = ("prcp", "srad", "tmax", "tmin", "vp")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def daymet_dates(year: int) -> tuple[date, ...]:
    start = date(int(year), 1, 1)
    return tuple(start + timedelta(days=offset) for offset in range(DAYMET_DAYS_PER_YEAR))


def write_county_daily_artifact(
    path: Path,
    *,
    variable: str,
    year: int,
    county_values: Mapping[str, Sequence[float]],
    source_report: Mapping[str, Any],
) -> tuple[Path, str]:
    if variable not in PRIMARY_VARIABLES:
        raise ValueError(f"unsupported primary Daymet variable: {variable}")
    counties = tuple(sorted(str(value).zfill(5) for value in county_values))
    if not counties:
        raise ValueError("county_values cannot be empty")
    values = np.stack([np.asarray(county_values[county], dtype=float) for county in counties])
    if values.shape != (len(counties), DAYMET_DAYS_PER_YEAR):
        raise ValueError(f"county daily artifact has invalid shape: {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("county daily artifact contains non-finite values")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite Daymet artifact: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            county_fips=np.asarray(counties, dtype="U5"),
            values=values.astype(np.float64),
        )
    os.replace(temporary, path)
    checksum = sha256_file(path)
    sidecar = path.with_suffix(".json")
    sidecar_temporary = sidecar.with_suffix(sidecar.suffix + ".tmp")
    payload = {
        "format": "phase2-daymet-county-daily-v1",
        "variable": variable,
        "year": int(year),
        "county_count": len(counties),
        "day_count": DAYMET_DAYS_PER_YEAR,
        "first_date": daymet_dates(year)[0].isoformat(),
        "last_date": daymet_dates(year)[-1].isoformat(),
        "npz_file": path.name,
        "npz_sha256": checksum,
        "npz_size_bytes": path.stat().st_size,
        "source_report": dict(source_report),
    }
    sidecar_temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(sidecar_temporary, sidecar)
    return sidecar, sha256_file(sidecar)


def load_county_daily_artifact(path: Path) -> tuple[tuple[str, ...], np.ndarray, dict[str, Any]]:
    sidecar = path.with_suffix(".json")
    report = json.loads(sidecar.read_text(encoding="utf-8"))
    if sha256_file(path) != str(report.get("npz_sha256") or "").upper():
        raise ValueError(f"Daymet artifact checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as payload:
        counties = tuple(str(value).zfill(5) for value in payload["county_fips"].tolist())
        values = np.asarray(payload["values"], dtype=float)
    if values.shape != (len(counties), DAYMET_DAYS_PER_YEAR) or not np.isfinite(values).all():
        raise ValueError(f"invalid Daymet artifact content: {path}")
    return counties, values, report


def build_county_year_weather_features(
    variable_artifacts: Mapping[str, Path],
    *,
    year: int,
    windows: Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    if set(variable_artifacts) != set(PRIMARY_VARIABLES):
        raise ValueError(f"exactly these variables are required: {PRIMARY_VARIABLES}")
    arrays: dict[str, np.ndarray] = {}
    expected_counties: tuple[str, ...] | None = None
    for variable in PRIMARY_VARIABLES:
        counties, values, report = load_county_daily_artifact(variable_artifacts[variable])
        if int(report["year"]) != int(year) or str(report["variable"]) != variable:
            raise ValueError(f"Daymet artifact identity mismatch: {variable_artifacts[variable]}")
        if expected_counties is None:
            expected_counties = counties
        elif counties != expected_counties:
            raise ValueError("Daymet variable artifacts do not share identical county ordering")
        arrays[variable] = values
    assert expected_counties is not None
    tmax = arrays["tmax"]
    tmin = arrays["tmin"]
    gdd = np.maximum((np.minimum(tmax, 30.0) + np.maximum(tmin, 10.0)) / 2.0 - 10.0, 0.0)
    extreme_heat = (tmax >= 35.0).astype(float)
    dates = daymet_dates(year)
    day_of_year = np.asarray([item.timetuple().tm_yday for item in dates], dtype=int)
    rows: list[dict[str, Any]] = []
    for county_number, county in enumerate(expected_counties):
        row: dict[str, Any] = {"county_fips": county, "year": int(year)}
        for window in windows:
            name = str(window["name"])
            start, end = (int(value) for value in window["yday"])
            mask = (day_of_year >= start) & (day_of_year <= end)
            if int(mask.sum()) != end - start + 1:
                raise ValueError(f"window {name} is incomplete for {year}")
            row[f"{name}_prcp_sum"] = float(arrays["prcp"][county_number, mask].sum())
            for variable in ("srad", "tmax", "tmin", "vp"):
                row[f"{name}_{variable}_mean"] = float(
                    arrays[variable][county_number, mask].mean()
                )
            row[f"{name}_gdd_base10_cap30_sum"] = float(gdd[county_number, mask].sum())
            row[f"{name}_extreme_heat_days_tmax_ge_35_sum"] = float(
                extreme_heat[county_number, mask].sum()
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("county_fips", kind="stable").reset_index(drop=True)
