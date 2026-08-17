"""Five-point county weather construction for the frozen Phase 1 sensitivity gate."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ingest.daymet import load_daymet_point

POINT_ORDER = ("center", "north", "east", "south", "west")


def _rings(geometry: Mapping[str, Any]) -> list[list[tuple[float, float]]]:
    geometry_type = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if geometry_type == "Polygon":
        polygons = [coordinates]
    elif geometry_type == "MultiPolygon":
        polygons = coordinates
    else:
        raise ValueError(f"unsupported county geometry: {geometry_type!r}")
    output: list[list[tuple[float, float]]] = []
    for polygon in polygons:
        for ring in polygon:
            parsed = [(float(lon), float(lat)) for lon, lat in ring]
            if len(parsed) >= 4:
                output.append(parsed)
    if not output:
        raise ValueError("county geometry has no usable rings")
    return output


def point_on_segment(
    longitude: float,
    latitude: float,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    tolerance: float = 1e-10,
) -> bool:
    x1, y1 = start
    x2, y2 = end
    cross = (longitude - x1) * (y2 - y1) - (latitude - y1) * (x2 - x1)
    if abs(cross) > tolerance:
        return False
    return (
        min(x1, x2) - tolerance <= longitude <= max(x1, x2) + tolerance
        and min(y1, y2) - tolerance <= latitude <= max(y1, y2) + tolerance
    )


def point_in_geometry(longitude: float, latitude: float, geometry: Mapping[str, Any]) -> bool:
    """Boundary-inclusive even-odd point-in-polygon test across all rings."""

    inside = False
    for ring in _rings(geometry):
        previous = ring[-1]
        for current in ring:
            if point_on_segment(longitude, latitude, previous, current):
                return True
            x1, y1 = previous
            x2, y2 = current
            crosses = (y1 > latitude) != (y2 > latitude)
            if crosses:
                intersection_x = x1 + (latitude - y1) * (x2 - x1) / (y2 - y1)
                if intersection_x > longitude:
                    inside = not inside
            previous = current
    return inside


def _ray_intersections(
    longitude: float,
    latitude: float,
    geometry: Mapping[str, Any],
    direction: str,
    *,
    tolerance: float = 1e-12,
) -> list[float]:
    output: list[float] = []
    for ring in _rings(geometry):
        previous = ring[-1]
        for current in ring:
            x1, y1 = previous
            x2, y2 = current
            if direction in {"north", "south"}:
                if abs(x2 - x1) <= tolerance:
                    if abs(longitude - x1) <= tolerance:
                        output.extend([y1, y2])
                elif min(x1, x2) - tolerance <= longitude <= max(x1, x2) + tolerance:
                    fraction = (longitude - x1) / (x2 - x1)
                    if -tolerance <= fraction <= 1 + tolerance:
                        output.append(y1 + fraction * (y2 - y1))
            else:
                if abs(y2 - y1) <= tolerance:
                    if abs(latitude - y1) <= tolerance:
                        output.extend([x1, x2])
                elif min(y1, y2) - tolerance <= latitude <= max(y1, y2) + tolerance:
                    fraction = (latitude - y1) / (y2 - y1)
                    if -tolerance <= fraction <= 1 + tolerance:
                        output.append(x1 + fraction * (x2 - x1))
            previous = current
    if direction == "north":
        candidates = [value for value in output if value > latitude + tolerance]
    elif direction == "south":
        candidates = [value for value in output if value < latitude - tolerance]
    elif direction == "east":
        candidates = [value for value in output if value > longitude + tolerance]
    elif direction == "west":
        candidates = [value for value in output if value < longitude - tolerance]
    else:
        raise ValueError(f"unknown direction: {direction}")
    if not candidates:
        raise ValueError(f"no {direction} county-boundary intersection from representative point")
    return sorted({round(value, 12) for value in candidates})


def generate_five_points(
    longitude: float,
    latitude: float,
    geometry: Mapping[str, Any],
    *,
    boundary_fraction: float = 0.5,
) -> list[dict[str, float | str]]:
    if not 0 < boundary_fraction < 1:
        raise ValueError("boundary_fraction must lie strictly between zero and one")
    if not point_in_geometry(longitude, latitude, geometry):
        raise ValueError("representative point is outside the versioned county geometry")
    points: list[dict[str, float | str]] = [
        {"point_id": "center", "latitude": latitude, "longitude": longitude}
    ]
    for direction in POINT_ORDER[1:]:
        intersections = _ray_intersections(longitude, latitude, geometry, direction)
        boundary = min(intersections) if direction in {"north", "east"} else max(intersections)
        if direction in {"north", "south"}:
            candidate_latitude = latitude + boundary_fraction * (boundary - latitude)
            candidate_longitude = longitude
        else:
            candidate_latitude = latitude
            candidate_longitude = longitude + boundary_fraction * (boundary - longitude)
        if not point_in_geometry(candidate_longitude, candidate_latitude, geometry):
            raise ValueError(f"generated {direction} point is outside county geometry")
        points.append(
            {
                "point_id": direction,
                "latitude": candidate_latitude,
                "longitude": candidate_longitude,
            }
        )
    if len(points) != 5:
        raise AssertionError("five-point rule did not generate exactly five points")
    coordinates = {(round(float(p["latitude"]), 8), round(float(p["longitude"]), 8)) for p in points}
    if len(coordinates) != 5:
        raise ValueError("five-point rule generated duplicate coordinates")
    return points


def load_iowa_county_geometries(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    output: dict[str, dict[str, Any]] = {}
    for feature in payload.get("features", []):
        properties = feature.get("properties", {})
        if str(properties.get("STATEFP", "")) != "19":
            continue
        geoid = str(properties.get("GEOID", ""))
        if len(geoid) != 5 or geoid in output:
            raise ValueError(f"invalid or duplicate Iowa county geometry GEOID: {geoid!r}")
        output[geoid] = feature["geometry"]
    if len(output) != 99:
        raise ValueError(f"expected 99 Iowa county geometries, found {len(output)}")
    return output


def build_county_five_point_rows(
    center_rows: Iterable[Mapping[str, Any]],
    geometries: Mapping[str, Mapping[str, Any]],
    *,
    boundary_fraction: float = 0.5,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for center in sorted(center_rows, key=lambda row: str(row["county_fips"])):
        county_fips = str(center["county_fips"]).zfill(5)
        if county_fips not in geometries:
            raise ValueError(f"missing county geometry for {county_fips}")
        points = generate_five_points(
            float(center["longitude"]),
            float(center["latitude"]),
            geometries[county_fips],
            boundary_fraction=boundary_fraction,
        )
        for point in points:
            output.append(
                {
                    "county_fips": county_fips,
                    "county_name": str(center["county_name"]),
                    "point_id": point["point_id"],
                    "latitude": point["latitude"],
                    "longitude": point["longitude"],
                }
            )
    if len(output) != 495:
        raise ValueError(f"expected 495 Iowa county points, found {len(output)}")
    return output


def read_point_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def mean_daymet_points(
    point_paths: Sequence[Path],
    *,
    expected_points: int = 5,
) -> pd.DataFrame:
    if len(point_paths) != expected_points:
        raise ValueError(f"expected {expected_points} Daymet point files, found {len(point_paths)}")
    frames: list[pd.DataFrame] = []
    expected_keys: pd.DataFrame | None = None
    variables = ["dayl", "prcp", "srad", "swe", "tmax", "tmin", "vp"]
    for path in point_paths:
        frame = pd.DataFrame(load_daymet_point(path).records())
        if frame[["year", "yday", *variables]].isna().any().any():
            raise ValueError(f"Daymet contains missing values: {path}")
        frame["year"] = frame["year"].astype(int)
        frame["yday"] = frame["yday"].astype(int)
        keys = frame[["year", "yday"]].reset_index(drop=True)
        if expected_keys is None:
            expected_keys = keys
        elif not expected_keys.equals(keys):
            raise ValueError("five Daymet point files do not share identical year/yday rows")
        frames.append(frame[variables].astype(float))
    mean_values = np.mean(np.stack([frame.to_numpy() for frame in frames]), axis=0)
    result = expected_keys.copy()
    result[variables] = mean_values
    if not np.isfinite(result[variables].to_numpy()).all():
        raise ValueError("multi-point Daymet mean contains non-finite values")
    return result


def aggregate_mean_weather(
    point_paths: Sequence[Path],
    county_fips: str,
    implementation: Mapping[str, Any],
) -> list[dict[str, float | int | str]]:
    """Use the frozen Phase 1 feature code on an in-memory five-point daily mean."""

    mean_frame = mean_daymet_points(point_paths)
    # Keep one implementation of feature formulas by presenting a minimal Daymet-like
    # temporary object through a local copy of the Phase 1 aggregation loop.
    clipped_tmax = mean_frame["tmax"].clip(upper=30.0)
    clipped_tmin = mean_frame["tmin"].clip(lower=10.0)
    mean_frame["gdd"] = ((clipped_tmax + clipped_tmin) / 2.0 - 10.0).clip(lower=0.0)
    mean_frame["extreme_heat_days"] = (mean_frame["tmax"] >= 35.0).astype(float)
    aggregation = dict(implementation["features"]["daymet_aggregations"])
    windows = [
        (str(item["name"]), int(item["yday"][0]), int(item["yday"][1]))
        for item in implementation["features"]["daymet_windows"]
    ]
    output: list[dict[str, float | int | str]] = []
    for year, year_frame in mean_frame.groupby("year", sort=True):
        row: dict[str, float | int | str] = {"county_fips": county_fips, "year": int(year)}
        for window_name, start, end in windows:
            selected = year_frame[year_frame["yday"].between(start, end)]
            if len(selected) != end - start + 1:
                raise ValueError(f"incomplete multi-point Daymet window: {county_fips}, {year}")
            for variable, operation in aggregation.items():
                values = selected[variable].to_numpy(dtype=float)
                row[f"{window_name}_{variable}_{operation}"] = (
                    float(values.sum()) if operation == "sum" else float(values.mean())
                )
            row[f"{window_name}_gdd_sum"] = float(selected["gdd"].sum())
            row[f"{window_name}_extreme_heat_days_sum"] = float(
                selected["extreme_heat_days"].sum()
            )
        output.append(row)
    return output


def haversine_km(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    radius = 6371.0088
    lat1, lat2 = math.radians(latitude_a), math.radians(latitude_b)
    delta_latitude = math.radians(latitude_b - latitude_a)
    delta_longitude = math.radians(longitude_b - longitude_a)
    value = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_longitude / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(value))
