from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from src.features.area_weighted_weather import (
    AreaWeightError,
    aggregate_grid_values,
    build_county_grid_weights,
    daymet_lcc_forward,
    validate_weight_reports,
    weights_checksum,
    wgs84_internal_point,
)


def test_daymet_projection_matches_single_pixel_lcc_metadata() -> None:
    x, y = daymet_lcc_forward(-94.478164, 41.328528)
    assert x == pytest.approx(440703.7, abs=0.02)
    assert y == pytest.approx(-109510.21, abs=0.02)


def test_wgs84_internal_point_stays_inside_polygon() -> None:
    point = wgs84_internal_point(
        {
            "type": "Polygon",
            "coordinates": [[[-95.0, 41.0], [-94.0, 41.0], [-94.0, 42.0], [-95.0, 42.0], [-95.0, 41.0]]],
        }
    )
    assert -95.0 < point["longitude"] < -94.0
    assert 41.0 < point["latitude"] < 42.0


def test_exact_intersections_normalize_and_cover_polygon() -> None:
    geometry = box(0.0, 0.0, 1500.0, 1000.0)
    x = np.array([0.0, 1000.0, 2000.0])
    y = np.array([0.0, 1000.0])
    weights, report = build_county_grid_weights("19001", geometry, x, y)
    assert len(weights) == 4
    assert report["coverage_fraction"] == pytest.approx(1.0)
    assert sum(item.normalized_weight for item in weights) == pytest.approx(1.0)
    by_cell = {(item.y_index, item.x_index): item.intersection_area_m2 for item in weights}
    assert by_cell[(0, 0)] == pytest.approx(250_000.0)
    assert by_cell[(0, 1)] == pytest.approx(500_000.0)
    assert by_cell[(1, 0)] == pytest.approx(250_000.0)
    assert by_cell[(1, 1)] == pytest.approx(500_000.0)


def test_weighted_grid_aggregation_and_missing_fail_closed() -> None:
    geometry = box(-500.0, -500.0, 1500.0, 500.0)
    weights, _ = build_county_grid_weights(
        "19001", geometry, np.array([0.0, 1000.0]), np.array([0.0])
    )
    daily = np.array([[[2.0, 6.0]], [[4.0, 8.0]]])
    np.testing.assert_allclose(aggregate_grid_values(daily, weights), [4.0, 6.0])
    daily[0, 0, 1] = np.nan
    with pytest.raises(AreaWeightError, match="missing or non-finite"):
        aggregate_grid_values(daily, weights)


def test_weight_report_gate_and_checksum_are_deterministic() -> None:
    geometry = box(-500.0, -500.0, 1500.0, 500.0)
    weights, report = build_county_grid_weights(
        "19001", geometry, np.array([0.0, 1000.0]), np.array([0.0])
    )
    assert validate_weight_reports([report])["status"] == "PASS"
    changed = dict(report, coverage_fraction=0.9)
    assert validate_weight_reports([changed])["status"] == "FAIL"
    assert weights_checksum(weights) == weights_checksum(list(reversed(weights)))


def test_non_daymet_grid_spacing_is_rejected() -> None:
    with pytest.raises(AreaWeightError, match="1,000 m"):
        build_county_grid_weights(
            "19001",
            box(-500.0, -500.0, 1500.0, 500.0),
            np.array([0.0, 900.0]),
            np.array([0.0]),
        )
