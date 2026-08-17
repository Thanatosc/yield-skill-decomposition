"""Leakage-safe county linear detrending for S2/S3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class TrendFitError(ValueError):
    """Raised when a trend cannot be fit from the declared training fold."""


def _fit_line(years: np.ndarray, values: np.ndarray) -> tuple[float, float] | None:
    if len(years) < 2 or len(np.unique(years)) < 2:
        return None
    design = np.column_stack((years.astype(float), np.ones(len(years))))
    coefficients, *_ = np.linalg.lstsq(design, values.astype(float), rcond=None)
    slope, intercept = (float(coefficients[0]), float(coefficients[1]))
    if not np.isfinite(slope) or not np.isfinite(intercept):
        return None
    return slope, intercept


@dataclass(frozen=True)
class TrendModel:
    """A trend model fitted exclusively on one outer training fold."""

    county_column: str
    year_column: str
    target_column: str
    min_observations: int
    county_coefficients: dict[str, tuple[float, float]]
    global_coefficients: tuple[float, float] | None
    global_mean: float
    fit_years: tuple[int, ...]
    fallback_counties: tuple[str, ...]

    def _trend_for_county(self, county: str, years: np.ndarray) -> np.ndarray:
        coefficients = self.county_coefficients.get(str(county))
        if coefficients is None:
            coefficients = self.global_coefficients
        if coefficients is None:
            return np.full(len(years), self.global_mean, dtype=float)
        slope, intercept = coefficients
        return slope * years.astype(float) + intercept

    def predict_trend(self, frame: pd.DataFrame) -> np.ndarray:
        required = {self.county_column, self.year_column}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"frame is missing trend columns: {missing}")
        years = pd.to_numeric(frame[self.year_column], errors="coerce")
        if years.isna().any():
            raise ValueError("trend prediction years cannot be missing")
        values = np.empty(len(frame), dtype=float)
        counties = frame[self.county_column].astype(str).to_numpy()
        year_values = years.to_numpy(dtype=float)
        for county in pd.unique(counties):
            indices = np.flatnonzero(counties == county)
            values[indices] = self._trend_for_county(str(county), year_values[indices])
        return values

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Return target anomalies; target values are never used during fitting."""

        if self.target_column not in frame.columns:
            raise ValueError(f"frame is missing target column {self.target_column!r}")
        target = pd.to_numeric(frame[self.target_column], errors="coerce")
        if target.isna().any() or not np.isfinite(target.to_numpy(dtype=float)).all():
            raise ValueError("target contains missing or non-finite values")
        return target.to_numpy(dtype=float) - self.predict_trend(frame)

    def reconstruct(self, frame: pd.DataFrame, anomaly_prediction: Any) -> np.ndarray:
        anomaly = np.asarray(anomaly_prediction, dtype=float)
        if anomaly.ndim != 1 or len(anomaly) != len(frame):
            raise ValueError("anomaly_prediction must be a one-dimensional vector matching frame")
        if not np.isfinite(anomaly).all():
            raise ValueError("anomaly_prediction contains non-finite values")
        return self.predict_trend(frame) + anomaly

    def as_dict(self) -> dict[str, Any]:
        return {
            "county_column": self.county_column,
            "year_column": self.year_column,
            "target_column": self.target_column,
            "min_observations": self.min_observations,
            "county_coefficients": {
                key: [value[0], value[1]] for key, value in sorted(self.county_coefficients.items())
            },
            "global_coefficients": list(self.global_coefficients) if self.global_coefficients else None,
            "global_mean": self.global_mean,
            "fit_years": list(self.fit_years),
            "fallback_counties": list(self.fallback_counties),
            "fit_scope": "outer_train_only",
        }


def fit_trend_model(
    train_frame: pd.DataFrame,
    *,
    target_column: str = "yield",
    county_column: str = "county_fips",
    year_column: str = "year",
    min_observations: int = 2,
) -> TrendModel:
    """Fit county lines, with a preregistered global-line/global-mean fallback."""

    if min_observations < 2:
        raise ValueError("min_observations must be at least 2")
    required = {target_column, county_column, year_column}
    missing = sorted(required - set(train_frame.columns))
    if missing:
        raise ValueError(f"training frame is missing columns: {missing}")
    if train_frame.empty:
        raise TrendFitError("cannot fit a trend on an empty training frame")
    years = pd.to_numeric(train_frame[year_column], errors="coerce")
    targets = pd.to_numeric(train_frame[target_column], errors="coerce")
    if years.isna().any() or targets.isna().any():
        raise TrendFitError("training years and targets must be numeric and non-missing")
    year_array = years.to_numpy(dtype=float)
    target_array = targets.to_numpy(dtype=float)
    if not np.isfinite(year_array).all() or not np.isfinite(target_array).all():
        raise TrendFitError("training years and targets must be finite")

    global_coefficients = _fit_line(year_array, target_array)
    global_mean = float(np.mean(target_array))
    county_coefficients: dict[str, tuple[float, float]] = {}
    fallback: list[str] = []
    for county, group in train_frame.groupby(county_column, sort=True):
        group_years = pd.to_numeric(group[year_column]).to_numpy(dtype=float)
        group_targets = pd.to_numeric(group[target_column]).to_numpy(dtype=float)
        coefficients = (
            _fit_line(group_years, group_targets)
            if len(group) >= min_observations
            else None
        )
        if coefficients is None:
            fallback.append(str(county))
        else:
            county_coefficients[str(county)] = coefficients

    return TrendModel(
        county_column=county_column,
        year_column=year_column,
        target_column=target_column,
        min_observations=min_observations,
        county_coefficients=county_coefficients,
        global_coefficients=global_coefficients,
        global_mean=global_mean,
        fit_years=tuple(sorted({int(value) for value in year_array})),
        fallback_counties=tuple(sorted(fallback)),
    )


def fit_fold_local_trend(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    *,
    target_column: str = "yield",
    county_column: str = "county_fips",
    year_column: str = "year",
    min_observations: int = 2,
) -> tuple[TrendModel, np.ndarray, np.ndarray]:
    """Fit on train rows and return train anomalies plus test trend values.

    The test target is intentionally not required: callers can reconstruct model
    predictions without ever passing held-out labels into the fit operation.
    """

    model = fit_trend_model(
        train_frame,
        target_column=target_column,
        county_column=county_column,
        year_column=year_column,
        min_observations=min_observations,
    )
    train_anomaly = model.transform(train_frame)
    test_trend = model.predict_trend(test_frame)
    return model, train_anomaly, test_trend
