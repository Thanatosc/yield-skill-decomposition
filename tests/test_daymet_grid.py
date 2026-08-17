from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from src.features.area_weighted_weather import GridWeight, sha256_file
from src.ingest import daymet_grid
from src.ingest.daymet_grid import (
    DAYMET_X_METERS,
    DAYMET_Y_METERS,
    DaymetGridError,
    aggregate_sparse_window,
    build_sparse_county_weight_plan,
    build_sparse_county_weight_plan_arrays,
    daymet_https_uri,
    daymet_opendap_uri,
    daymet_s3_uri,
    load_sparse_weight_plan,
    load_weight_manifest,
    validate_daymet_coordinates,
    validate_daymet_time_axis,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = PROJECT_ROOT / ".tmp"


def test_daymet_s3_uri_is_frozen_and_validated() -> None:
    assert daymet_s3_uri("prcp", 2000).endswith(
        "/daymet_v4_daily_na_prcp_2000.nc"
    )
    with pytest.raises(ValueError):
        daymet_s3_uri("bad", 2000)
    assert daymet_https_uri("prcp", 2024) == (
        "https://data.ornldaac.earthdata.nasa.gov/protected/"
        "daymet/Daymet_Daily_V4R1/data/daymet_v4_daily_na_prcp_2024.nc"
    )
    assert daymet_opendap_uri("prcp", 2024) == (
        "https://opendap.earthdata.nasa.gov/collections/"
        "C2532426483-ORNL_CLOUD/granules/"
        "Daymet_Daily_V4R1.daymet_v4_daily_na_prcp_2024.nc"
    )


def test_weight_manifest_round_trip() -> None:
    payload = {
        "manifest": {"status": "PASS"},
        "weights": [
            {
                "county_fips": "19001",
                "x_index": 4,
                "y_index": 5,
                "x_center_m": 1000.0,
                "y_center_m": 2000.0,
                "intersection_area_m2": 500000.0,
                "normalized_weight": 1.0,
            }
        ],
    }
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        path = Path(temporary) / "weights.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        weights, manifest = load_weight_manifest(path)
    assert weights["19001"][0].x_index == 4
    assert manifest["status"] == "PASS"


def test_compact_weight_matrix_round_trip() -> None:
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        root = Path(temporary)
        matrix = root / "weights.weights.npz"
        np.savez_compressed(
            matrix,
            county_fips=np.asarray(["19001"], dtype="U5"),
            x_index=np.asarray([4], dtype=np.int32),
            y_index=np.asarray([5], dtype=np.int32),
            x_center_m=np.asarray([1000.0]),
            y_center_m=np.asarray([2000.0]),
            intersection_area_m2=np.asarray([500000.0]),
            normalized_weight=np.asarray([1.0]),
        )
        path = root / "weights.json"
        path.write_text(
            json.dumps(
                {
                    "manifest": {
                        "status": "PASS",
                        "weights_file_sha256": sha256_file(matrix),
                    },
                    "weights_file": matrix.name,
                }
            ),
            encoding="utf-8",
        )
        weights, manifest = load_weight_manifest(path)
    assert weights["19001"][0].y_index == 5
    assert manifest["weights_file"] == "weights.weights.npz"


def test_compact_weight_matrix_builds_sparse_plan_without_row_objects() -> None:
    x_indices = np.asarray([4, 5], dtype=np.int32)
    y_indices = np.asarray([5, 5], dtype=np.int32)
    plan = build_sparse_county_weight_plan_arrays(
        np.asarray(["19001", "19001"]),
        x_indices,
        y_indices,
        np.asarray([0.25, 0.75]),
        x_center_m=DAYMET_X_METERS[x_indices],
        y_center_m=DAYMET_Y_METERS[y_indices],
    )
    assert plan.county_fips == ("19001",)
    np.testing.assert_allclose(np.asarray(plan.weight_matrix.sum(axis=1)).ravel(), [1.0])


def test_compact_weight_matrix_loads_reusable_sparse_plan() -> None:
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        root = Path(temporary)
        matrix = root / "weights.weights.npz"
        np.savez_compressed(
            matrix,
            county_fips=np.asarray(["19001"], dtype="U5"),
            x_index=np.asarray([4], dtype=np.int32),
            y_index=np.asarray([5], dtype=np.int32),
            x_center_m=np.asarray([DAYMET_X_METERS[4]]),
            y_center_m=np.asarray([DAYMET_Y_METERS[5]]),
            intersection_area_m2=np.asarray([500000.0]),
            normalized_weight=np.asarray([1.0]),
        )
        path = root / "weights.json"
        path.write_text(
            json.dumps(
                {
                    "manifest": {
                        "status": "PASS",
                        "weights_file_sha256": sha256_file(matrix),
                    },
                    "weights_file": matrix.name,
                }
            ),
            encoding="utf-8",
        )
        plan, manifest = load_sparse_weight_plan(path)
    assert plan.county_fips == ("19001",)
    assert manifest["weight_row_count_loaded"] == 1


def test_compact_weight_matrix_checksum_fails_closed() -> None:
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        root = Path(temporary)
        matrix = root / "weights.weights.npz"
        matrix.write_bytes(b"tampered")
        path = root / "weights.json"
        path.write_text(
            json.dumps(
                {
                    "manifest": {"weights_file_sha256": "0" * 64},
                    "weights_file": matrix.name,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(DaymetGridError, match="checksum"):
            load_weight_manifest(path)


def test_official_coordinates_accept_kilometers_and_reject_shift() -> None:
    x, y, report = validate_daymet_coordinates(
        DAYMET_X_METERS / 1000.0,
        DAYMET_Y_METERS / 1000.0,
        x_units="km",
        y_units="km",
    )
    np.testing.assert_allclose(x, DAYMET_X_METERS)
    np.testing.assert_allclose(y, DAYMET_Y_METERS)
    assert report["status"] == "PASS"
    shifted = DAYMET_X_METERS.copy()
    shifted[0] += 1.0
    with pytest.raises(DaymetGridError, match="frozen official grid"):
        validate_daymet_coordinates(shifted, DAYMET_Y_METERS, x_units="m", y_units="m")


def test_daymet_calendar_keeps_leap_day_and_omits_december_31() -> None:
    origin = date(1950, 1, 1)
    start = date(2020, 1, 1)
    first = (start - origin).days
    report = validate_daymet_time_axis(
        np.arange(first, first + 365),
        units="days since 1950-01-01 00:00:00",
        calendar="standard",
        year=2020,
    )
    assert report["leap_day_present"] is True
    assert report["last_date"] == "2020-12-30"
    with pytest.raises(DaymetGridError, match="exactly 365"):
        validate_daymet_time_axis(
            np.arange(first, first + 366),
            units="days since 1950-01-01 00:00:00",
            calendar="standard",
            year=2020,
        )


def _weight(county: str, y: int, x: int, value: float) -> GridWeight:
    return GridWeight(county, x, y, float(x), float(y), value, value)


def test_sparse_batched_aggregation_is_batch_invariant_and_fail_closed() -> None:
    weights = {
        "17001": [_weight("17001", 1, 1, 0.25), _weight("17001", 1, 2, 0.75)],
        "19001": [_weight("19001", 2, 1, 0.5), _weight("19001", 2, 2, 0.5)],
    }
    plan = build_sparse_county_weight_plan(weights)
    values = np.arange(4 * 4 * 4, dtype=float).reshape(4, 4, 4)
    one = aggregate_sparse_window(values, plan, batch_days=1)
    four = aggregate_sparse_window(values, plan, batch_days=4)
    np.testing.assert_allclose(one, four)
    expected_first = [0.25 * values[0, 1, 1] + 0.75 * values[0, 1, 2],
                      0.5 * values[0, 2, 1] + 0.5 * values[0, 2, 2]]
    np.testing.assert_allclose(one[0], expected_first)
    values[0, 1, 2] = -9999.0
    with pytest.raises(DaymetGridError, match="fill"):
        aggregate_sparse_window(values, plan, fill_values=[-9999.0])


def test_remote_array_adapter_materializes_lazy_data_payload() -> None:
    class LazySlice:
        def __init__(self, data: np.ndarray) -> None:
            self.data = data

    class LazyVariable:
        def __init__(self) -> None:
            self.shape = (2, 3)
            self.attributes = {"units": "m"}

        def __getitem__(self, key: object) -> LazySlice:
            values = np.arange(6).reshape(self.shape)
            return LazySlice(values[key])

    adapter = daymet_grid._RemoteArrayAdapter(LazyVariable())
    assert adapter.shape == (2, 3)
    assert adapter.attrs["units"] == "m"
    np.testing.assert_array_equal(adapter[:, 1:], [[1, 2], [4, 5]])


def test_remote_array_adapter_retries_transient_slice_failure() -> None:
    class FlakyVariable:
        def __init__(self) -> None:
            self.shape = (2, 2)
            self.attributes = {}
            self.calls = 0

        def __getitem__(self, key: object) -> np.ndarray:
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("temporary remote EOF")
            return np.arange(4).reshape(self.shape)[key]

    variable = FlakyVariable()
    adapter = daymet_grid._RemoteArrayAdapter(variable, retry_delays=(0.0,))
    np.testing.assert_array_equal(adapter[:], [[0, 1], [2, 3]])
    assert variable.calls == 2
