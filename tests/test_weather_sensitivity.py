from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.run_phase1_weather_sensitivity import build_curl_command
from src.features.weather_sensitivity import (
    POINT_ORDER,
    aggregate_mean_weather,
    build_county_five_point_rows,
    generate_five_points,
    load_iowa_county_geometries,
    mean_daymet_points,
    point_in_geometry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = yaml.safe_load(
    (PROJECT_ROOT / "configs" / "phase1_implementation_freeze_v0.1.yaml").read_text(
        encoding="utf-8"
    )
)
GEOMETRY_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "reference"
    / "census_citysdk_2015_us_county_20m.geojson"
)
DAYMET_SAMPLE = PROJECT_ROOT / "data" / "raw" / "weather" / "daymet_iowa_point_2000.json"


def test_generate_five_points_uses_cardinal_midpoints_inside_polygon() -> None:
    geometry = {
        "type": "Polygon",
        "coordinates": [[[-2.0, -1.0], [2.0, -1.0], [2.0, 1.0], [-2.0, 1.0], [-2.0, -1.0]]],
    }
    points = generate_five_points(0.0, 0.0, geometry, boundary_fraction=0.5)
    assert [point["point_id"] for point in points] == list(POINT_ORDER)
    coordinates = {
        point["point_id"]: (point["longitude"], point["latitude"]) for point in points
    }
    assert coordinates == {
        "center": (0.0, 0.0),
        "north": (0.0, 0.5),
        "east": (1.0, 0.0),
        "south": (0.0, -0.5),
        "west": (-1.0, 0.0),
    }
    assert all(point_in_geometry(lon, lat, geometry) for lon, lat in coordinates.values())


@pytest.mark.skipif(not GEOMETRY_PATH.is_file(), reason="requires local Census geometry")
def test_versioned_iowa_geometry_generates_five_unique_points_per_county() -> None:
    geometries = load_iowa_county_geometries(GEOMETRY_PATH)
    centers = pd.read_csv(
        PROJECT_ROOT / "configs" / "iowa_county_daymet_points_v2024.csv",
        dtype={"county_fips": str},
    ).to_dict("records")
    points = build_county_five_point_rows(centers, geometries)
    frame = pd.DataFrame(points)
    assert len(frame) == 495
    assert frame["county_fips"].nunique() == 99
    assert set(frame.groupby("county_fips").size()) == {5}
    assert set(frame["point_id"]) == set(POINT_ORDER)
    assert not frame.duplicated(["county_fips", "latitude", "longitude"]).any()


@pytest.mark.skipif(not DAYMET_SAMPLE.is_file(), reason="requires the local Daymet sample")
def test_identical_daymet_points_reproduce_single_point_features(tmp_path: Path) -> None:
    source = DAYMET_SAMPLE
    paths: list[Path] = []
    for point_id in POINT_ORDER:
        target = tmp_path / f"{point_id}.json"
        target.write_bytes(source.read_bytes())
        paths.append(target)
    mean = mean_daymet_points(paths)
    payload = json.loads(source.read_text(encoding="utf-8"))
    first_day = payload["data"]
    assert float(mean.iloc[0]["prcp"]) == float(first_day["prcp (mm/day)"][0])
    rows = aggregate_mean_weather(paths, "19001", IMPLEMENTATION)
    assert len(rows) == 1
    assert rows[0]["year"] == 2000
    assert np.isfinite(
        [value for key, value in rows[0].items() if key not in {"county_fips"}]
    ).all()


def test_curl_transport_is_compressed_and_has_a_bounded_timeout(tmp_path: Path) -> None:
    command = build_curl_command("https://example.test/daymet", tmp_path / "point.json", 240)
    assert "--tlsv1.2" in command
    assert "--http1.1" in command
    assert "--compressed" in command
    assert command[command.index("--max-time") + 1] == "240"
