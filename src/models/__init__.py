"""Models, fold-matched baselines, and evaluation helpers."""

from .baselines import (
    ClimatologyBaseline,
    SpatialNearestNeighborBaseline,
    TrendExtrapolationBaseline,
    fit_fold_matched_climatology,
    fit_fold_matched_spatial_nearest_neighbor,
    fit_fold_matched_trend_extrapolation,
)
from .metrics import (
    descriptive_metrics,
    oof_metrics,
    sequential_attribution,
)
from .phase1 import fit_predict_with_parameters, parameter_grid, tune_and_fit_predict

__all__ = [
    "ClimatologyBaseline",
    "SpatialNearestNeighborBaseline",
    "TrendExtrapolationBaseline",
    "descriptive_metrics",
    "fit_fold_matched_climatology",
    "fit_fold_matched_spatial_nearest_neighbor",
    "fit_fold_matched_trend_extrapolation",
    "fit_predict_with_parameters",
    "oof_metrics",
    "parameter_grid",
    "sequential_attribution",
    "tune_and_fit_predict",
]
