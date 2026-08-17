"""Primary OOF metrics and preregistered sequential contrasts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _paired_arrays(y_true: Sequence[float], y_pred: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    if truth.ndim != 1 or prediction.ndim != 1 or len(truth) != len(prediction):
        raise ValueError("y_true and y_pred must be matching one-dimensional arrays")
    if len(truth) == 0 or not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("metric inputs must be non-empty and finite")
    return truth, prediction


def oof_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float | None]:
    truth, prediction = _paired_arrays(y_true, y_pred)
    residual = prediction - truth
    mse = float(np.mean(residual**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residual)))
    denominator = float(np.sum((truth - np.mean(truth)) ** 2))
    r2 = None if denominator == 0 else float(1 - np.sum(residual**2) / denominator)
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "n": len(truth)}


def descriptive_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float | None]:
    """Alias documenting that R² is descriptive, not an attribution input."""

    return oof_metrics(y_true, y_pred)


def relative_mse_gap(reference_mse: float, comparison_mse: float) -> float:
    if not np.isfinite(reference_mse) or not np.isfinite(comparison_mse):
        raise ValueError("MSE values must be finite")
    if reference_mse <= 0:
        raise ValueError("reference MSE must be positive for a relative gap")
    return float((comparison_mse - reference_mse) / reference_mse)


def sequential_attribution(mse_by_scheme: Mapping[str, float]) -> dict[str, float]:
    """Return signed, order-dependent MSE contrasts (negative values allowed)."""

    required = {"S0", "S1", "S2", "S3"}
    missing = sorted(required - set(mse_by_scheme))
    if missing:
        raise ValueError(f"missing scheme MSE values: {missing}")
    values = {key: float(mse_by_scheme[key]) for key in required}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("scheme MSE values must be finite")
    return {
        "split_contrast": values["S1"] - values["S0"],
        "trend_contrast": values["S2"] - values["S1"],
        "spatial_contrast": values["S3"] - values["S2"],
    }


def weather_skill(model_mse_s3: float, climatology_mse_s3: float) -> float:
    if climatology_mse_s3 <= 0 or not np.isfinite(climatology_mse_s3):
        raise ValueError("S3 climatology MSE must be positive and finite")
    if not np.isfinite(model_mse_s3):
        raise ValueError("model MSE must be finite")
    return float(1 - model_mse_s3 / climatology_mse_s3)


def common_row_metrics(
    rows: Sequence[Any],
    y_true: Sequence[float],
    predictions: Mapping[str, Sequence[float]],
) -> dict[str, dict[str, float | None]]:
    """Compute metrics after requiring the same row identifiers for all schemes."""

    row_ids = list(rows)
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("rows must contain unique identifiers")
    output: dict[str, dict[str, float | None]] = {}
    for name, prediction in predictions.items():
        output[name] = oof_metrics(y_true, prediction)
    return output
