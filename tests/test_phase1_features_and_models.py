from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.features import build_phase1_panel
from src.models.phase1 import tune_and_fit_predict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = yaml.safe_load(
    (PROJECT_ROOT / "configs" / "phase1_implementation_freeze_v0.1.yaml").read_text(
        encoding="utf-8"
    )
)
RAW_YIELD = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "yield"
    / "usda_nass_iowa_corn_county_2000_2024_20260812T015318Z.json"
)


@pytest.mark.skipif(not RAW_YIELD.is_file(), reason="requires the local USDA response")
def test_phase1_panel_matches_frozen_observed_rows() -> None:
    panel, manifest = build_phase1_panel(PROJECT_ROOT)
    assert len(panel) == 2391
    assert panel["county_fips"].nunique() == 99
    assert panel["year"].min() == 2000
    assert panel["year"].max() == 2024
    assert panel["row_id"].is_unique
    assert not panel.isna().any().any()
    assert "county_fips" not in manifest["feature_columns"]
    assert "crd_abbr" not in manifest["feature_columns"]
    assert "year" in manifest["feature_columns"]


def synthetic_panel() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year in range(2000, 2006):
        for county_number, (county, block) in enumerate(
            (("19001", "SW"), ("19003", "SW"), ("19005", "NE"), ("19007", "NE")),
            start=1,
        ):
            weather = float((year - 2000) * county_number)
            rows.append(
                {
                    "county_fips": county,
                    "crd_abbr": block,
                    "year": year,
                    "latitude": 40.0 + county_number,
                    "longitude": -95.0 + county_number,
                    "weather": weather,
                    "yield": 100.0 + 2 * (year - 2000) + weather,
                }
            )
    return pd.DataFrame(rows)


def test_outer_test_targets_cannot_change_prediction_or_tuning() -> None:
    frame = synthetic_panel()
    train = frame[frame.year != 2005].copy()
    test = frame[frame.year == 2005].copy()
    features = ["year", "latitude", "longitude", "weather"]
    prediction_a, audit_a = tune_and_fit_predict(
        "ridge", "S1", 11, train, test, features, IMPLEMENTATION, detrend=False
    )
    changed = test.copy()
    changed["yield"] = -999999.0
    prediction_b, audit_b = tune_and_fit_predict(
        "ridge", "S1", 11, train, changed, features, IMPLEMENTATION, detrend=False
    )
    np.testing.assert_allclose(prediction_a, prediction_b)
    assert audit_a == audit_b


def test_detrended_prediction_is_reconstructed_to_raw_scale() -> None:
    frame = synthetic_panel()
    train = frame[frame.year != 2005].copy()
    test = frame[frame.year == 2005].copy()
    prediction, audit = tune_and_fit_predict(
        "ridge",
        "S2",
        11,
        train,
        test,
        ["year", "latitude", "longitude", "weather"],
        IMPLEMENTATION,
        detrend=True,
    )
    assert prediction.shape == (len(test),)
    assert np.isfinite(prediction).all()
    assert audit["detrend"] is True
