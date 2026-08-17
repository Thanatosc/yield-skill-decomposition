"""Build the leakage-free county-year feature panel for Phase 1.

The weather inputs are contemporaneous covariates, while the calendar year and
coordinates are ordinary predictors.  No historical yield, county identity, or
target-derived statistic is constructed here.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ingest.daymet import load_daymet_point
from src.ingest.usda_nass import NassYieldQuery, normalize_yield_rows, partition_target_county_rows


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"configuration must be an object: {path}")
    return payload


def _windows(config: Mapping[str, Any]) -> list[tuple[str, int, int]]:
    output: list[tuple[str, int, int]] = []
    for item in config["features"]["daymet_windows"]:
        start, end = (int(value) for value in item["yday"])
        if not 1 <= start <= end <= 365:
            raise ValueError(f"invalid Daymet window: {item}")
        output.append((str(item["name"]), start, end))
    if len({name for name, _, _ in output}) != len(output):
        raise ValueError("Daymet window names must be unique")
    return output


def _aggregate_weather_file(
    path: Path,
    county_fips: str,
    implementation: Mapping[str, Any],
) -> list[dict[str, float | int | str]]:
    point = load_daymet_point(path)
    frame = pd.DataFrame(point.records())
    numeric_columns = ["year", "yday", "dayl", "prcp", "srad", "swe", "tmax", "tmin", "vp"]
    if frame[numeric_columns].isna().any().any():
        raise ValueError(f"Daymet contains missing values: {path}")
    frame["year"] = frame["year"].astype(int)
    frame["yday"] = frame["yday"].astype(int)
    clipped_tmax = frame["tmax"].clip(upper=30.0)
    clipped_tmin = frame["tmin"].clip(lower=10.0)
    frame["gdd"] = ((clipped_tmax + clipped_tmin) / 2.0 - 10.0).clip(lower=0.0)
    frame["extreme_heat_days"] = (frame["tmax"] >= 35.0).astype(float)

    aggregation = dict(implementation["features"]["daymet_aggregations"])
    output: list[dict[str, float | int | str]] = []
    for year, year_frame in frame.groupby("year", sort=True):
        row: dict[str, float | int | str] = {"county_fips": county_fips, "year": int(year)}
        for window_name, start, end in _windows(implementation):
            selected = year_frame[year_frame["yday"].between(start, end)]
            expected = end - start + 1
            if len(selected) != expected:
                raise ValueError(
                    f"Daymet window {window_name} has {len(selected)} rows, expected {expected}: {path}, {year}"
                )
            for variable, operation in aggregation.items():
                values = selected[variable].to_numpy(dtype=float)
                value = float(np.sum(values)) if operation == "sum" else float(np.mean(values))
                row[f"{window_name}_{variable}_{operation}"] = value
            row[f"{window_name}_gdd_sum"] = float(selected["gdd"].sum())
            row[f"{window_name}_extreme_heat_days_sum"] = float(
                selected["extreme_heat_days"].sum()
            )
        output.append(row)
    return output


def build_phase1_panel(
    project_root: Path,
    *,
    protocol_path: Path | None = None,
    implementation_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return the observed-target Phase 1 panel and a machine-readable manifest."""

    root = project_root.resolve()
    protocol_path = protocol_path or root / "configs" / "phase1_kill_test.yaml"
    implementation_path = implementation_path or root / "configs" / "phase1_implementation_freeze_v0.1.yaml"
    protocol = _load_yaml(protocol_path)
    implementation = _load_yaml(implementation_path)

    mapping_path = root / protocol["schemes"]["S3_joint_year_spatial_block"]["spatial_mapping"]
    points_path = root / "configs" / "iowa_county_daymet_points_v2024.csv"
    mapping = pd.read_csv(mapping_path, dtype=str)
    points = pd.read_csv(points_path, dtype={"county_fips": str})
    expected_counties = mapping["county_fips"].astype(str).str.zfill(5).tolist()
    if len(expected_counties) != 99 or len(set(expected_counties)) != 99:
        raise ValueError("versioned Iowa mapping must contain 99 unique counties")

    raw_yield_path = root / protocol["data"]["yield_raw_file"]
    envelope = json.loads(raw_yield_path.read_text(encoding="utf-8"))
    raw_rows = envelope["response"]["data"]
    query = NassYieldQuery(
        state_alpha="IA",
        commodity_desc=str(protocol["data"]["crop"]).upper(),
        start_year=int(protocol["data"]["years"][0]),
        end_year=int(protocol["data"]["years"][1]),
    )
    yield_rows = normalize_yield_rows(raw_rows, query)
    yield_rows, partition = partition_target_county_rows(yield_rows, expected_counties)
    if partition["status"] == "FAIL":
        raise ValueError("USDA response contains unexpected counties")
    yield_frame = pd.DataFrame(
        {
            "county_fips": [str(row["county_fips"]).zfill(5) for row in yield_rows if row["value"] is not None],
            "year": [int(row["year"]) for row in yield_rows if row["value"] is not None],
            "yield": [float(row["value"]) for row in yield_rows if row["value"] is not None],
        }
    )
    if yield_frame.duplicated(["county_fips", "year"]).any():
        raise ValueError("yield panel contains duplicate county-years")

    weather_dir = root / "data" / "raw" / "weather" / "daymet_iowa_counties_v4r1"
    weather_rows: list[dict[str, float | int | str]] = []
    for county_fips in expected_counties:
        weather_rows.extend(
            _aggregate_weather_file(
                weather_dir / f"county_{county_fips}.json",
                county_fips,
                implementation,
            )
        )
    weather_frame = pd.DataFrame(weather_rows)
    if len(weather_frame) != 2475 or weather_frame.duplicated(["county_fips", "year"]).any():
        raise ValueError("weather panel must contain exactly 2,475 unique county-years")

    geography = points.merge(
        mapping[["county_fips", "crd_abbr", "crd_number", "crd_name"]],
        on="county_fips",
        how="inner",
        validate="one_to_one",
        suffixes=("_point", "_mapping"),
    )
    for column in ("crd_abbr", "crd_number", "crd_name"):
        point_column = f"{column}_point"
        mapping_column = f"{column}_mapping"
        if point_column in geography and mapping_column in geography:
            if not (geography[point_column].astype(str) == geography[mapping_column].astype(str)).all():
                raise ValueError(f"point and mapping files disagree on {column}")
            geography[column] = geography[mapping_column]
    geography = geography[["county_fips", "county_name", "latitude", "longitude", "crd_abbr", "crd_number", "crd_name"]]
    panel = (
        yield_frame.merge(weather_frame, on=["county_fips", "year"], how="left", validate="one_to_one")
        .merge(geography, on="county_fips", how="left", validate="many_to_one")
        .sort_values(["year", "county_fips"], kind="stable")
        .reset_index(drop=True)
    )
    if len(panel) != int(protocol["data"]["observed_county_years"]):
        raise ValueError("observed Phase 1 row count does not match the frozen protocol")
    if panel.isna().any().any():
        missing = panel.columns[panel.isna().any()].tolist()
        raise ValueError(f"processed Phase 1 panel contains missing values: {missing}")
    panel["row_id"] = panel["county_fips"] + "_" + panel["year"].astype(str)
    feature_columns = [
        "year",
        "latitude",
        "longitude",
        *[column for column in weather_frame.columns if column not in {"county_fips", "year"}],
    ]
    manifest = {
        "row_count": len(panel),
        "county_count": int(panel["county_fips"].nunique()),
        "year_min": int(panel["year"].min()),
        "year_max": int(panel["year"].max()),
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "target_column": "yield",
        "weather_representation": protocol["data"]["phase1_weather_scope"],
        "target_imputation": "prohibited",
        "yield_raw_file": str(raw_yield_path.relative_to(root)),
        "daymet_file_count": 99,
        "implementation_freeze": str(implementation_path.relative_to(root)),
    }
    return panel, manifest
