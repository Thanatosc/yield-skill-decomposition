from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from src.features.phase2_weather import (
    PRIMARY_VARIABLES,
    build_county_year_weather_features,
    load_county_daily_artifact,
    write_county_daily_artifact,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = PROJECT_ROOT / ".tmp"


def test_atomic_daily_artifacts_build_frozen_features() -> None:
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        root = Path(temporary)
        artifacts = {}
        for variable in PRIMARY_VARIABLES:
            value = {"prcp": 1.0, "srad": 2.0, "tmax": 35.0, "tmin": 15.0, "vp": 3.0}[variable]
            path = root / f"{variable}_2020.npz"
            write_county_daily_artifact(
                path,
                variable=variable,
                year=2020,
                county_values={"17001": np.full(365, value)},
                source_report={"status": "PASS"},
            )
            artifacts[variable] = path
        counties, values, report = load_county_daily_artifact(artifacts["prcp"])
        assert counties == ("17001",)
        assert values.shape == (1, 365)
        assert report["year"] == 2020
        frame = build_county_year_weather_features(
            artifacts,
            year=2020,
            windows=[{"name": "early", "yday": [91, 151]}],
        )
    assert frame.loc[0, "early_prcp_sum"] == 61.0
    assert frame.loc[0, "early_tmax_mean"] == 35.0
    assert frame.loc[0, "early_gdd_base10_cap30_sum"] == 762.5
    assert frame.loc[0, "early_extreme_heat_days_tmax_ge_35_sum"] == 61.0
