"""Frozen five-model factory and outer-train-only tuning for Phase 2."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

# The implementation freeze requires one model thread.  Set this before
# importing scikit-learn/joblib so Windows does not probe every logical core.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.detrend.trend import fit_trend_model

MODEL_NAMES = (
    "ridge",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "xgboost",
)



class SingleThreadHistGradientBoostingRegressor(HistGradientBoostingRegressor):
    """HistGradientBoosting with the frozen one-thread execution contract."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            return super().fit(X, y, sample_weight=sample_weight)


def make_estimator(model_name: str, parameters: Mapping[str, Any], seed: int) -> Any:
    values = dict(parameters)
    if model_name == "ridge":
        return Pipeline(
            [("scale", StandardScaler()), ("model", Ridge(alpha=float(values["alpha"])))]
        )
    if model_name == "random_forest":
        return RandomForestRegressor(random_state=int(seed), n_jobs=1, **values)
    if model_name == "extra_trees":
        return ExtraTreesRegressor(random_state=int(seed), n_jobs=1, **values)
    if model_name == "hist_gradient_boosting":
        return SingleThreadHistGradientBoostingRegressor(random_state=int(seed), **values)
    if model_name == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=int(seed),
            n_jobs=1,
            verbosity=0,
            **values,
        )
    raise ValueError(f"unknown Phase 2 model: {model_name}")


def parameter_grid(model_name: str, implementation: Mapping[str, Any]) -> list[dict[str, Any]]:
    if model_name not in MODEL_NAMES:
        raise ValueError(f"unknown Phase 2 model: {model_name}")
    rows = implementation["models"][model_name]["parameter_grid"]
    return [dict(item) for item in rows]


def _fit_predict(
    model_name: str,
    parameters: Mapping[str, Any],
    seed: int,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    detrend: bool,
    min_trend_observations: int,
) -> np.ndarray:
    estimator = make_estimator(model_name, parameters, seed)
    x_train = train[list(feature_columns)].to_numpy(dtype=float)
    x_validation = validation[list(feature_columns)].to_numpy(dtype=float)
    if detrend:
        trend = fit_trend_model(train, min_observations=min_trend_observations)
        estimator.fit(x_train, trend.transform(train))
        return trend.reconstruct(validation, estimator.predict(x_validation))
    estimator.fit(x_train, train["yield"].to_numpy(dtype=float))
    return np.asarray(estimator.predict(x_validation), dtype=float)


def tune_and_fit_predict(
    model_name: str,
    seed: int,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    implementation: Mapping[str, Any],
    inner_folds: Sequence[tuple[np.ndarray, np.ndarray, str]],
    *,
    detrend: bool = False,
    min_trend_observations: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Tune on caller-supplied outer-train folds, then predict untouched outer test rows."""

    if not inner_folds:
        raise ValueError("at least one inner fold is required")
    working = train_frame.reset_index(drop=True)
    candidates = parameter_grid(model_name, implementation)
    audits: list[dict[str, Any]] = []
    for candidate_number, parameters in enumerate(candidates):
        errors: list[np.ndarray] = []
        fold_rows: list[dict[str, Any]] = []
        for inner_train, inner_validation, fold_id in inner_folds:
            prediction = _fit_predict(
                model_name,
                parameters,
                seed,
                working.iloc[np.asarray(inner_train, dtype=int)],
                working.iloc[np.asarray(inner_validation, dtype=int)],
                feature_columns,
                detrend=detrend,
                min_trend_observations=min_trend_observations,
            )
            truth = working.iloc[np.asarray(inner_validation, dtype=int)]["yield"].to_numpy(float)
            squared = (prediction - truth) ** 2
            errors.append(squared)
            fold_rows.append({"fold_id": fold_id, "mse": float(squared.mean()), "n": len(squared)})
        audits.append(
            {
                "candidate_number": candidate_number,
                "parameters": parameters,
                "inner_oof_mse": float(np.concatenate(errors).mean()),
                "fold_scores": fold_rows,
            }
        )
    selected = min(audits, key=lambda item: (item["inner_oof_mse"], item["candidate_number"]))
    prediction = _fit_predict(
        model_name,
        selected["parameters"],
        seed,
        train_frame,
        test_frame,
        feature_columns,
        detrend=detrend,
        min_trend_observations=min_trend_observations,
    )
    return prediction, {
        "model": model_name,
        "seed": int(seed),
        "outer_train_rows": len(train_frame),
        "outer_test_rows": len(test_frame),
        "detrend": bool(detrend),
        "selected_parameters": selected["parameters"],
        "selected_inner_oof_mse": selected["inner_oof_mse"],
        "candidates": audits,
        "tuning_scope": "outer_train_only",
        "preprocessing_scope": "inner_train_only_then_outer_train_only",
    }
