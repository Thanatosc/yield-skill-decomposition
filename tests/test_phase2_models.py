from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.models.phase2 import MODEL_NAMES, make_estimator, parameter_grid, tune_and_fit_predict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def implementation() -> dict:
    return yaml.safe_load(
        (PROJECT_ROOT / "configs" / "phase2_implementation_freeze_v0.1.yaml").read_text(
            encoding="utf-8"
        )
    )


def synthetic_frame() -> pd.DataFrame:
    rows = []
    for county_number, county in enumerate(("17001", "17003", "19001", "19003")):
        for year in range(2000, 2006):
            rows.append(
                {
                    "county_fips": county,
                    "year": year,
                    "x1": county_number + (year - 2000) / 10,
                    "x2": (county_number + 1) * (year - 1999),
                    "yield": 80 + 2 * county_number + 1.5 * (year - 2000),
                }
            )
    return pd.DataFrame(rows)


def test_all_frozen_estimators_fit_offline() -> None:
    config = implementation()
    frame = synthetic_frame()
    train = frame.iloc[:20]
    test = frame.iloc[20:]
    for model_name in MODEL_NAMES:
        estimator = make_estimator(model_name, parameter_grid(model_name, config)[0], seed=11)
        estimator.fit(train[["x1", "x2"]], train["yield"])
        prediction = np.asarray(estimator.predict(test[["x1", "x2"]]), dtype=float)
        assert prediction.shape == (4,)
        assert np.isfinite(prediction).all()


def test_outer_test_targets_cannot_change_phase2_tuning_or_prediction() -> None:
    config = implementation()
    frame = synthetic_frame()
    train = frame.iloc[:18].copy()
    test = frame.iloc[18:].copy()
    inner_folds = [
        (np.arange(0, 12), np.arange(12, 18), "inner_a"),
        (np.arange(6, 18), np.arange(0, 6), "inner_b"),
    ]
    first, first_audit = tune_and_fit_predict(
        "ridge", 11, train, test, ["x1", "x2"], config, inner_folds
    )
    changed = test.copy()
    changed["yield"] = changed["yield"] + 10000
    second, second_audit = tune_and_fit_predict(
        "ridge", 11, train, changed, ["x1", "x2"], config, inner_folds
    )
    np.testing.assert_allclose(first, second)
    assert first_audit["selected_parameters"] == second_audit["selected_parameters"]
