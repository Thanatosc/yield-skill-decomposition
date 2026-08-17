"""Fold-matched zero-intelligence baselines.

Every ``fit_*`` function accepts only an outer training frame.  Passing a test
frame to a fit function is intentionally impossible in the public API, which
keeps the information-set boundary visible in callers and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.detrend.trend import TrendModel, fit_trend_model


def _numeric_target(frame: pd.DataFrame, target_column: str) -> np.ndarray:
    if target_column not in frame.columns:
        raise ValueError(f"frame is missing target column {target_column!r}")
    values = pd.to_numeric(frame[target_column], errors="coerce").to_numpy(dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("baseline training target must be non-empty and finite")
    return values


def _require_columns(frame: pd.DataFrame, columns: set[str]) -> None:
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise ValueError(f"frame is missing baseline columns: {missing}")
    if frame.empty:
        raise ValueError("baseline training frame cannot be empty")


@dataclass(frozen=True)
class ClimatologyBaseline:
    target_column: str
    county_column: str
    spatial_column: str | None
    county_means: dict[str, float]
    spatial_means: dict[str, float]
    global_mean: float
    fallback_order: tuple[str, ...]
    fit_row_count: int

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        _require_columns(frame, {self.county_column} | ({self.spatial_column} if self.spatial_column else set()))
        counties = frame[self.county_column].astype(str).to_numpy()
        blocks = (
            frame[self.spatial_column].astype(str).to_numpy()
            if self.spatial_column
            else np.full(len(frame), "", dtype=object)
        )
        output = np.empty(len(frame), dtype=float)
        for index, (county, block) in enumerate(zip(counties, blocks, strict=True)):
            if county in self.county_means:
                output[index] = self.county_means[county]
            elif block in self.spatial_means:
                output[index] = self.spatial_means[block]
            else:
                output[index] = self.global_mean
        return output

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": "fold_matched_climatology",
            "target_column": self.target_column,
            "county_column": self.county_column,
            "spatial_column": self.spatial_column,
            "fallback_order": list(self.fallback_order),
            "fit_row_count": self.fit_row_count,
            "fit_county_count": len(self.county_means),
            "fit_spatial_block_count": len(self.spatial_means),
            "global_mean": self.global_mean,
            "fit_scope": "outer_train_only",
        }


def fit_fold_matched_climatology(
    train_frame: pd.DataFrame,
    *,
    target_column: str = "yield",
    county_column: str = "county_fips",
    spatial_column: str | None = "crd_abbr",
) -> ClimatologyBaseline:
    columns = {target_column, county_column} | ({spatial_column} if spatial_column else set())
    _require_columns(train_frame, columns)
    target = _numeric_target(train_frame, target_column)
    working = train_frame.copy()
    working["__target_numeric"] = target
    county_means = (
        working.assign(__county=working[county_column].astype(str))
        .groupby("__county", sort=True)["__target_numeric"]
        .mean()
        .to_dict()
    )
    if spatial_column:
        spatial_means = (
            working.assign(__spatial=working[spatial_column].astype(str))
            .groupby("__spatial", sort=True)["__target_numeric"]
            .mean()
            .to_dict()
        )
    else:
        spatial_means = {}
    return ClimatologyBaseline(
        target_column=target_column,
        county_column=county_column,
        spatial_column=spatial_column,
        county_means={str(key): float(value) for key, value in county_means.items()},
        spatial_means={str(key): float(value) for key, value in spatial_means.items()},
        global_mean=float(np.mean(target)),
        fallback_order=("county_mean", "spatial_mean", "global_train_mean"),
        fit_row_count=len(train_frame),
    )


@dataclass(frozen=True)
class TrendExtrapolationBaseline:
    trend_model: TrendModel

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.trend_model.predict_trend(frame)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": "fold_matched_trend_extrapolation",
            "trend_model": self.trend_model.as_dict(),
            "fit_scope": "outer_train_only",
        }


def fit_fold_matched_trend_extrapolation(
    train_frame: pd.DataFrame,
    *,
    target_column: str = "yield",
    county_column: str = "county_fips",
    year_column: str = "year",
    min_observations: int = 2,
) -> TrendExtrapolationBaseline:
    return TrendExtrapolationBaseline(
        fit_trend_model(
            train_frame,
            target_column=target_column,
            county_column=county_column,
            year_column=year_column,
            min_observations=min_observations,
        )
    )


def _haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    radius = 6371.0088
    lat1_rad, lon1_rad = np.radians([lat1, lon1])
    lat2_rad, lon2_rad = np.radians(lat2), np.radians(lon2)
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    a = np.sin(delta_lat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@dataclass(frozen=True)
class SpatialNearestNeighborBaseline:
    target_column: str
    county_column: str
    latitude_column: str
    longitude_column: str
    reference_counties: tuple[str, ...]
    reference_latitudes: np.ndarray
    reference_longitudes: np.ndarray
    reference_values: np.ndarray
    global_mean: float
    fit_row_count: int
    fallback: str

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        _require_columns(frame, {self.latitude_column, self.longitude_column})
        latitudes = pd.to_numeric(frame[self.latitude_column], errors="coerce").to_numpy(dtype=float)
        longitudes = pd.to_numeric(frame[self.longitude_column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(latitudes).all() or not np.isfinite(longitudes).all():
            raise ValueError("test coordinates must be finite")
        output = np.empty(len(frame), dtype=float)
        for index, (latitude, longitude) in enumerate(zip(latitudes, longitudes, strict=True)):
            distances = _haversine_km(latitude, longitude, self.reference_latitudes, self.reference_longitudes)
            nearest = int(np.argmin(distances))
            output[index] = self.reference_values[nearest]
        return output

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": "fold_matched_spatial_nearest_neighbor",
            "target_column": self.target_column,
            "county_column": self.county_column,
            "coordinate_columns": [self.latitude_column, self.longitude_column],
            "fit_row_count": self.fit_row_count,
            "reference_county_count": len(self.reference_counties),
            "fallback": self.fallback,
            "fit_scope": "outer_train_only",
        }


def fit_fold_matched_spatial_nearest_neighbor(
    train_frame: pd.DataFrame,
    *,
    target_column: str = "yield",
    county_column: str = "county_fips",
    latitude_column: str = "latitude",
    longitude_column: str = "longitude",
) -> SpatialNearestNeighborBaseline:
    _require_columns(train_frame, {target_column, county_column, latitude_column, longitude_column})
    target = _numeric_target(train_frame, target_column)
    working = train_frame.copy()
    working["__target_numeric"] = target
    working["__county_key"] = working[county_column].astype(str)
    working["__lat"] = pd.to_numeric(working[latitude_column], errors="coerce")
    working["__lon"] = pd.to_numeric(working[longitude_column], errors="coerce")
    if working[["__lat", "__lon"]].isna().any().any():
        raise ValueError("training coordinates must be numeric and non-missing")
    grouped = (
        working.groupby("__county_key", sort=True)
        .agg(
            value=("__target_numeric", "mean"),
            latitude=("__lat", "first"),
            longitude=("__lon", "first"),
        )
        .reset_index()
    )
    return SpatialNearestNeighborBaseline(
        target_column=target_column,
        county_column=county_column,
        latitude_column=latitude_column,
        longitude_column=longitude_column,
        reference_counties=tuple(grouped["__county_key"].astype(str).tolist()),
        reference_latitudes=grouped["latitude"].to_numpy(dtype=float),
        reference_longitudes=grouped["longitude"].to_numpy(dtype=float),
        reference_values=grouped["value"].to_numpy(dtype=float),
        global_mean=float(np.mean(target)),
        fit_row_count=len(train_frame),
        fallback="global_train_mean_if_no_reference_coordinate",
    )


def fit_fold_matched_baselines(
    train_frame: pd.DataFrame,
    *,
    target_column: str = "yield",
    county_column: str = "county_fips",
    spatial_column: str = "crd_abbr",
    year_column: str = "year",
    latitude_column: str = "latitude",
    longitude_column: str = "longitude",
) -> dict[str, Any]:
    """Fit all preregistered baselines from one outer training frame."""

    return {
        "fold_matched_climatology": fit_fold_matched_climatology(
            train_frame,
            target_column=target_column,
            county_column=county_column,
            spatial_column=spatial_column,
        ),
        "fold_matched_trend_extrapolation": fit_fold_matched_trend_extrapolation(
            train_frame,
            target_column=target_column,
            county_column=county_column,
            year_column=year_column,
        ),
        "fold_matched_spatial_nearest_neighbor": fit_fold_matched_spatial_nearest_neighbor(
            train_frame,
            target_column=target_column,
            county_column=county_column,
            latitude_column=latitude_column,
            longitude_column=longitude_column,
        ),
    }
