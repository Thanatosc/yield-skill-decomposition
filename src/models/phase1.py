"""Fold-local model selection and fitting for the Phase 1 Kill Test."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.detrend.trend import fit_trend_model


def _make_estimator(model_name: str, parameters: Mapping[str, Any], seed: int) -> Any:
    if model_name == "ridge":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=float(parameters["alpha"]))),
            ]
        )
    if model_name == "xgboost":
        return XGBRegressor(
            objective="reg:squarederror",
            tree_method="hist",
            random_state=int(seed),
            n_jobs=1,
            verbosity=0,
            **dict(parameters),
        )
    raise ValueError(f"unknown model: {model_name}")


def parameter_grid(model_name: str, implementation: Mapping[str, Any]) -> list[dict[str, Any]]:
    if model_name == "ridge":
        return [
            {"alpha": float(value)}
            for value in implementation["models"]["ridge"]["alpha_grid"]
        ]
    if model_name == "xgboost":
        return [dict(item) for item in implementation["models"]["xgboost"]["parameter_grid"]]
    raise ValueError(f"unknown model: {model_name}")


def _sample_validation_values(values: Sequence[Any], maximum: int) -> list[Any]:
    unique = sorted(set(values))
    if len(unique) <= maximum:
        return unique
    positions = np.linspace(0, len(unique) - 1, maximum)
    return [unique[round(position)] for position in positions]


def _inner_folds(frame: pd.DataFrame, scheme: str, seed: int, maximum: int) -> list[tuple[np.ndarray, np.ndarray, str]]:
    years = frame["year"].astype(int).to_numpy()
    if scheme == "S0":
        labels = frame["year"].astype(int).to_numpy()
        n_splits = min(maximum, int(pd.Series(labels).value_counts().min()))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [
            (train.astype(int), validation.astype(int), f"random_{number:02d}")
            for number, (train, validation) in enumerate(
                splitter.split(np.zeros(len(frame)), labels),
                start=1,
            )
        ]
    if scheme in {"S1", "S2"}:
        validation_years = _sample_validation_values(years.tolist(), maximum)
        return [
            (
                np.flatnonzero(years != validation_year),
                np.flatnonzero(years == validation_year),
                f"year_{validation_year}",
            )
            for validation_year in validation_years
        ]
    if scheme == "S1b":
        validation_years = sorted(set(years))[-maximum:]
        return [
            (
                np.flatnonzero(years < validation_year),
                np.flatnonzero(years == validation_year),
                f"rolling_year_{validation_year}",
            )
            for validation_year in validation_years
            if np.any(years < validation_year)
        ]
    if scheme == "S3":
        cells = sorted(set(zip(years.tolist(), frame["crd_abbr"].astype(str), strict=True)))
        cells = _sample_validation_values(cells, maximum)
        blocks = frame["crd_abbr"].astype(str).to_numpy()
        return [
            (
                np.flatnonzero((years != year) & (blocks != block)),
                np.flatnonzero((years == year) & (blocks == block)),
                f"year_{year}_block_{block}",
            )
            for year, block in cells
            if np.any((years != year) & (blocks != block))
            and np.any((years == year) & (blocks == block))
        ]
    raise ValueError(f"unsupported scheme for inner tuning: {scheme}")


def _fit_predict_one(
    model_name: str,
    parameters: Mapping[str, Any],
    seed: int,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    detrend: bool,
    min_trend_observations: int,
) -> np.ndarray:
    estimator = _make_estimator(model_name, parameters, seed)
    x_train = train_frame[list(feature_columns)].to_numpy(dtype=float)
    x_validation = validation_frame[list(feature_columns)].to_numpy(dtype=float)
    if detrend:
        trend = fit_trend_model(train_frame, min_observations=min_trend_observations)
        y_train = trend.transform(train_frame)
        estimator.fit(x_train, y_train)
        return trend.reconstruct(validation_frame, estimator.predict(x_validation))
    estimator.fit(x_train, train_frame["yield"].to_numpy(dtype=float))
    return np.asarray(estimator.predict(x_validation), dtype=float)


def tune_and_fit_predict(
    model_name: str,
    scheme: str,
    seed: int,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    implementation: Mapping[str, Any],
    *,
    detrend: bool,
    min_trend_observations: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select parameters using only outer-train rows, then predict the outer test."""

    maximum = int(implementation["tuning"]["inner_folds"])
    folds = _inner_folds(train_frame.reset_index(drop=True), scheme, seed, maximum)
    if not folds:
        raise ValueError(f"no inner folds available for {scheme}")
    candidates = parameter_grid(model_name, implementation)
    candidate_scores: list[dict[str, Any]] = []
    working = train_frame.reset_index(drop=True)
    for candidate_number, parameters in enumerate(candidates):
        squared_errors: list[np.ndarray] = []
        fold_scores: list[dict[str, Any]] = []
        for inner_train, inner_validation, fold_id in folds:
            inner_train_frame = working.iloc[inner_train].copy()
            inner_validation_frame = working.iloc[inner_validation].copy()
            prediction = _fit_predict_one(
                model_name,
                parameters,
                seed,
                inner_train_frame,
                inner_validation_frame,
                feature_columns,
                detrend=detrend,
                min_trend_observations=min_trend_observations,
            )
            truth = inner_validation_frame["yield"].to_numpy(dtype=float)
            errors = (prediction - truth) ** 2
            squared_errors.append(errors)
            fold_scores.append(
                {"fold_id": fold_id, "mse": float(np.mean(errors)), "n": len(errors)}
            )
        score = float(np.mean(np.concatenate(squared_errors)))
        candidate_scores.append(
            {
                "candidate_number": candidate_number,
                "parameters": dict(parameters),
                "inner_oof_mse": score,
                "fold_scores": fold_scores,
            }
        )
    best = min(candidate_scores, key=lambda item: (item["inner_oof_mse"], item["candidate_number"]))
    prediction = _fit_predict_one(
        model_name,
        best["parameters"],
        seed,
        train_frame,
        test_frame,
        feature_columns,
        detrend=detrend,
        min_trend_observations=min_trend_observations,
    )
    audit = {
        "model": model_name,
        "scheme": scheme,
        "seed": seed,
        "outer_train_rows": len(train_frame),
        "outer_test_rows": len(test_frame),
        "detrend": detrend,
        "selected_parameters": best["parameters"],
        "selected_inner_oof_mse": best["inner_oof_mse"],
        "candidates": candidate_scores,
        "tuning_scope": "outer_train_only",
        "preprocessing_scope": "inner_train_only_then_outer_train_only",
    }
    return prediction, audit


def fit_predict_with_parameters(
    model_name: str,
    seed: int,
    parameters: Mapping[str, Any],
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    detrend: bool,
    min_trend_observations: int = 2,
) -> np.ndarray:
    """Fit one frozen parameter choice without inspecting test targets."""

    return _fit_predict_one(
        model_name,
        parameters,
        seed,
        train_frame,
        test_frame,
        feature_columns,
        detrend=detrend,
        min_trend_observations=min_trend_observations,
    )
