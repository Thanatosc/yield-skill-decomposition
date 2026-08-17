"""Exact county-area weighting for the Daymet 1 km projected grid.

The geometry code intentionally has no GeoPandas dependency.  County GeoJSON
coordinates are transformed directly into Daymet's ellipsoidal Lambert
Conformal Conic CRS, then intersected with square grid-cell footprints.
"""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DAYMET_CELL_SIZE_M = 1000.0
DAYMET_HALF_CELL_M = DAYMET_CELL_SIZE_M / 2.0
DAYMET_PROJECTION = {
    "semi_major_axis_m": 6378137.0,
    "inverse_flattening": 298.257223563,
    "standard_parallels_deg": (25.0, 60.0),
    "latitude_of_projection_origin_deg": 42.5,
    "longitude_of_central_meridian_deg": -100.0,
}


class AreaWeightError(ValueError):
    """Raised when a geometry or weight artifact violates the frozen contract."""


@dataclass(frozen=True)
class GridWeight:
    county_fips: str
    x_index: int
    y_index: int
    x_center_m: float
    y_center_m: float
    intersection_area_m2: float
    normalized_weight: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "county_fips": self.county_fips,
            "x_index": self.x_index,
            "y_index": self.y_index,
            "x_center_m": self.x_center_m,
            "y_center_m": self.y_center_m,
            "intersection_area_m2": self.intersection_area_m2,
            "normalized_weight": self.normalized_weight,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def daymet_lcc_forward(longitude_deg: float, latitude_deg: float) -> tuple[float, float]:
    """Project WGS84-like lon/lat to the Daymet ellipsoidal LCC grid."""

    if not (-180.0 <= longitude_deg <= 180.0 and -90.0 < latitude_deg < 90.0):
        raise AreaWeightError("longitude/latitude are outside valid projection bounds")
    a = float(DAYMET_PROJECTION["semi_major_axis_m"])
    inverse_flattening = float(DAYMET_PROJECTION["inverse_flattening"])
    flattening = 1.0 / inverse_flattening
    eccentricity = math.sqrt(flattening * (2.0 - flattening))
    phi1, phi2 = map(math.radians, DAYMET_PROJECTION["standard_parallels_deg"])
    phi0 = math.radians(float(DAYMET_PROJECTION["latitude_of_projection_origin_deg"]))
    lambda0 = math.radians(float(DAYMET_PROJECTION["longitude_of_central_meridian_deg"]))
    phi = math.radians(latitude_deg)
    longitude = math.radians(longitude_deg)

    def m(value: float) -> float:
        return math.cos(value) / math.sqrt(1.0 - eccentricity**2 * math.sin(value) ** 2)

    def t(value: float) -> float:
        ratio = (1.0 - eccentricity * math.sin(value)) / (
            1.0 + eccentricity * math.sin(value)
        )
        return math.tan(math.pi / 4.0 - value / 2.0) / ratio ** (eccentricity / 2.0)

    n = (math.log(m(phi1)) - math.log(m(phi2))) / (
        math.log(t(phi1)) - math.log(t(phi2))
    )
    factor = m(phi1) / (n * t(phi1) ** n)
    rho = a * factor * t(phi) ** n
    rho0 = a * factor * t(phi0) ** n
    theta = n * (longitude - lambda0)
    return rho * math.sin(theta), rho0 - rho * math.cos(theta)


def _shapely() -> tuple[Any, Any, Any]:
    try:
        from shapely.geometry import box, shape
        from shapely.ops import transform
    except ImportError as exc:
        raise RuntimeError(
            "Shapely is required for Phase 2 area weights; install the project dependencies."
        ) from exc
    return box, shape, transform


def project_geojson_geometry(geometry: Mapping[str, Any]) -> Any:
    """Return a valid Daymet-projected Shapely polygon or multipolygon."""

    _, shape, transform = _shapely()
    polygon = shape(dict(geometry))
    if polygon.is_empty or polygon.geom_type not in {"Polygon", "MultiPolygon"}:
        raise AreaWeightError("county geometry must be a non-empty Polygon or MultiPolygon")
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.is_empty or not polygon.is_valid:
        raise AreaWeightError("county geometry could not be repaired")

    def project(x: Any, y: Any, z: Any = None) -> Any:
        x_values = np.asarray(x, dtype=float)
        y_values = np.asarray(y, dtype=float)
        projected = [
            daymet_lcc_forward(float(lon), float(lat))
            for lon, lat in zip(x_values.ravel(), y_values.ravel(), strict=True)
        ]
        px = np.asarray([value[0] for value in projected]).reshape(x_values.shape)
        py = np.asarray([value[1] for value in projected]).reshape(y_values.shape)
        if np.ndim(x) == 0:
            return float(px), float(py)
        return px, py

    output = transform(project, polygon)
    if output.is_empty or output.area <= 0 or not output.is_valid:
        raise AreaWeightError("projected county geometry is invalid or has zero area")
    return output


def wgs84_internal_point(geometry: Mapping[str, Any]) -> dict[str, float]:
    """Return a boundary-safe internal WGS84 point for static coordinates."""

    _, shape, _ = _shapely()
    polygon = shape(dict(geometry))
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    point = polygon.representative_point()
    if point.is_empty:
        raise AreaWeightError("county geometry has no internal representative point")
    return {"longitude": float(point.x), "latitude": float(point.y)}


def load_county_geometries(
    path: Path,
    *,
    state_fips: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load, validate, and project requested counties from a GeoJSON file."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features") if isinstance(payload, Mapping) else None
    if not isinstance(features, list):
        raise AreaWeightError("county GeoJSON must contain a feature list")
    requested_states = {str(value).zfill(2) for value in state_fips}
    counties: dict[str, Any] = {}
    names: dict[str, str] = {}
    internal_points: dict[str, dict[str, float]] = {}
    for feature in features:
        if not isinstance(feature, Mapping):
            continue
        properties = feature.get("properties")
        geometry = feature.get("geometry")
        if not isinstance(properties, Mapping) or not isinstance(geometry, Mapping):
            continue
        state = str(properties.get("STATEFP") or "").zfill(2)
        county = str(properties.get("COUNTYFP") or "").zfill(3)
        geoid = str(properties.get("GEOID") or f"{state}{county}").zfill(5)
        if state not in requested_states:
            continue
        if len(geoid) != 5 or not geoid.isdigit() or not geoid.startswith(state):
            raise AreaWeightError(f"invalid county GEOID: {geoid!r}")
        if geoid in counties:
            raise AreaWeightError(f"duplicate county GEOID: {geoid}")
        counties[geoid] = project_geojson_geometry(geometry)
        names[geoid] = str(properties.get("NAME") or "")
        internal_points[geoid] = wgs84_internal_point(geometry)
    if not counties:
        raise AreaWeightError("no requested county geometry was found")
    by_state = {state: sum(fips.startswith(state) for fips in counties) for state in requested_states}
    missing_states = sorted(state for state, count in by_state.items() if count == 0)
    if missing_states:
        raise AreaWeightError(f"county geometry is missing requested states: {missing_states}")
    manifest = {
        "source_file": str(path),
        "sha256": sha256_file(path),
        "feature_count": len(counties),
        "state_counts": dict(sorted(by_state.items())),
        "county_names": dict(sorted(names.items())),
        "county_internal_points": dict(sorted(internal_points.items())),
        "projection": DAYMET_PROJECTION,
    }
    return dict(sorted(counties.items())), manifest


def load_census_county_zip(
    path: Path,
    *,
    state_fips: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load requested counties directly from an official Census shapefile ZIP."""

    try:
        import shapefile
    except ImportError as exc:
        raise RuntimeError("pyshp is required to read Census boundary ZIP files") from exc
    requested_states = {str(value).zfill(2) for value in state_fips}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        members: dict[str, str] = {}
        for suffix in (".shp", ".shx", ".dbf"):
            matches = [name for name in names if name.lower().endswith(suffix)]
            if len(matches) != 1:
                raise AreaWeightError(
                    f"Census ZIP must contain exactly one {suffix} member, found {matches}"
                )
            members[suffix] = matches[0]
        with (
            archive.open(members[".shp"]) as shp,
            archive.open(members[".shx"]) as shx,
            archive.open(members[".dbf"]) as dbf,
        ):
            reader = shapefile.Reader(shp=shp, shx=shx, dbf=dbf)
            fields = [field[0] for field in reader.fields[1:]]
            required = {"STATEFP", "COUNTYFP", "GEOID", "NAME"}
            missing = sorted(required - set(fields))
            if missing:
                raise AreaWeightError(f"Census shapefile is missing fields: {missing}")
            counties: dict[str, Any] = {}
            names_by_fips: dict[str, str] = {}
            internal_points: dict[str, dict[str, float]] = {}
            for shape_record in reader.iterShapeRecords():
                record = dict(zip(fields, shape_record.record, strict=True))
                state = str(record.get("STATEFP") or "").zfill(2)
                if state not in requested_states:
                    continue
                county = str(record.get("COUNTYFP") or "").zfill(3)
                geoid = str(record.get("GEOID") or f"{state}{county}").zfill(5)
                if len(geoid) != 5 or not geoid.isdigit() or not geoid.startswith(state):
                    raise AreaWeightError(f"invalid Census county GEOID: {geoid!r}")
                if geoid in counties:
                    raise AreaWeightError(f"duplicate Census county GEOID: {geoid}")
                geometry = shape_record.shape.__geo_interface__
                counties[geoid] = project_geojson_geometry(geometry)
                names_by_fips[geoid] = str(record.get("NAME") or "")
                internal_points[geoid] = wgs84_internal_point(geometry)
    expected_counts = {"17": 102, "19": 99}
    by_state = {state: sum(fips.startswith(state) for fips in counties) for state in requested_states}
    count_failures = {
        state: {"expected": expected_counts[state], "observed": count}
        for state, count in by_state.items()
        if state in expected_counts and count != expected_counts[state]
    }
    if count_failures:
        raise AreaWeightError(f"Census county counts do not match: {count_failures}")
    if not counties:
        raise AreaWeightError("Census ZIP contains no requested counties")
    manifest = {
        "source_file": str(path),
        "source_format": "Census_shapefile_zip",
        "sha256": sha256_file(path),
        "archive_members": members,
        "feature_count": len(counties),
        "state_counts": dict(sorted(by_state.items())),
        "county_names": dict(sorted(names_by_fips.items())),
        "county_internal_points": dict(sorted(internal_points.items())),
        "projection": DAYMET_PROJECTION,
    }
    return dict(sorted(counties.items())), manifest


def _candidate_indices(coordinates: np.ndarray, lower: float, upper: float) -> np.ndarray:
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 1 or len(coordinates) == 0 or not np.isfinite(coordinates).all():
        raise AreaWeightError("grid coordinates must be a finite non-empty one-dimensional array")
    spacing = np.diff(coordinates)
    if len(spacing) and not (
        np.allclose(spacing, DAYMET_CELL_SIZE_M) or np.allclose(spacing, -DAYMET_CELL_SIZE_M)
    ):
        raise AreaWeightError("grid coordinates must use the frozen 1,000 m Daymet spacing")
    mask = (coordinates + DAYMET_HALF_CELL_M >= lower) & (
        coordinates - DAYMET_HALF_CELL_M <= upper
    )
    return np.flatnonzero(mask)


def build_county_grid_weights(
    county_fips: str,
    projected_geometry: Any,
    x_coordinates: Sequence[float],
    y_coordinates: Sequence[float],
) -> tuple[list[GridWeight], dict[str, Any]]:
    """Intersect one county with all candidate Daymet cells and normalize areas."""

    box, _, _ = _shapely()
    x_values = np.asarray(x_coordinates, dtype=float)
    y_values = np.asarray(y_coordinates, dtype=float)
    min_x, min_y, max_x, max_y = projected_geometry.bounds
    x_indices = _candidate_indices(x_values, min_x, max_x)
    y_indices = _candidate_indices(y_values, min_y, max_y)
    raw: list[tuple[int, int, float, float, float]] = []
    for y_index in y_indices:
        y_center = float(y_values[y_index])
        for x_index in x_indices:
            x_center = float(x_values[x_index])
            cell = box(
                x_center - DAYMET_HALF_CELL_M,
                y_center - DAYMET_HALF_CELL_M,
                x_center + DAYMET_HALF_CELL_M,
                y_center + DAYMET_HALF_CELL_M,
            )
            area = float(projected_geometry.intersection(cell).area)
            if area > 0.0:
                raw.append((int(x_index), int(y_index), x_center, y_center, area))
    if not raw:
        raise AreaWeightError(f"county {county_fips} intersects no Daymet grid cells")
    total = float(sum(item[4] for item in raw))
    polygon_area = float(projected_geometry.area)
    coverage = total / polygon_area
    weights = [
        GridWeight(
            county_fips=str(county_fips).zfill(5),
            x_index=x_index,
            y_index=y_index,
            x_center_m=x_center,
            y_center_m=y_center,
            intersection_area_m2=area,
            normalized_weight=area / total,
        )
        for x_index, y_index, x_center, y_center, area in raw
    ]
    weight_sum = float(sum(item.normalized_weight for item in weights))
    report = {
        "county_fips": str(county_fips).zfill(5),
        "grid_cell_count": len(weights),
        "polygon_area_m2": polygon_area,
        "covered_intersection_area_m2": total,
        "coverage_fraction": coverage,
        "weight_sum": weight_sum,
        "weight_sum_error": abs(weight_sum - 1.0),
        "maximum_cell_weight": max(item.normalized_weight for item in weights),
    }
    centroid = projected_geometry.representative_point()
    # Inverse projection is deliberately deferred to the builder, which has
    # access to the original WGS84 geometry.  These projected coordinates are
    # still useful for audit and for nearest-grid diagnostics.
    report["internal_x_m"] = float(centroid.x)
    report["internal_y_m"] = float(centroid.y)
    return weights, report


def validate_weight_reports(
    reports: Iterable[Mapping[str, Any]],
    *,
    minimum_coverage_fraction: float = 0.995,
    maximum_weight_sum_error: float = 1e-10,
) -> dict[str, Any]:
    items = [dict(item) for item in reports]
    if not items:
        raise AreaWeightError("weight report collection cannot be empty")
    failures = []
    for item in items:
        reasons: list[str] = []
        if float(item["coverage_fraction"]) < minimum_coverage_fraction:
            reasons.append("coverage_below_threshold")
        if float(item["weight_sum_error"]) > maximum_weight_sum_error:
            reasons.append("weight_sum_error_above_threshold")
        if int(item["grid_cell_count"]) < 1:
            reasons.append("no_positive_weight_cells")
        if reasons:
            failures.append({"county_fips": item["county_fips"], "reasons": reasons})
    return {
        "status": "PASS" if not failures else "FAIL",
        "county_count": len(items),
        "minimum_coverage_fraction": min(float(item["coverage_fraction"]) for item in items),
        "maximum_weight_sum_error": max(float(item["weight_sum_error"]) for item in items),
        "failures": failures,
    }


def aggregate_grid_values(
    values: np.ndarray,
    weights: Sequence[GridWeight],
    *,
    y_axis: int = -2,
    x_axis: int = -1,
) -> np.ndarray:
    """Area-weight a NumPy array whose final spatial axes match the full grid."""

    array = np.asarray(values, dtype=float)
    y_axis = y_axis % array.ndim
    x_axis = x_axis % array.ndim
    if y_axis == x_axis:
        raise AreaWeightError("x and y axes must differ")
    if not weights:
        raise AreaWeightError("weights cannot be empty")
    moved = np.moveaxis(array, (y_axis, x_axis), (-2, -1))
    spatial_values = np.stack(
        [moved[..., item.y_index, item.x_index] for item in weights],
        axis=-1,
    )
    if not np.isfinite(spatial_values).all():
        raise AreaWeightError("positive-weight Daymet cells contain missing or non-finite values")
    weight_values = np.asarray([item.normalized_weight for item in weights], dtype=float)
    return np.sum(spatial_values * weight_values, axis=-1)


def weights_checksum(weights: Sequence[GridWeight]) -> str:
    rows = [item.as_dict() for item in sorted(weights, key=lambda value: (value.county_fips, value.y_index, value.x_index))]
    rendered = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest().upper()
