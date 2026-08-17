from __future__ import annotations

import pandas as pd

from src.models.phase2_analysis import (
    missingness_subset_manifest,
    paired_county_bootstrap_mse_difference,
    pooled_oof_summary,
    sequential_contrast_summary,
    year_strata_summary,
)


def _scheme(name: str, prediction_offset: float) -> pd.DataFrame:
    rows = []
    for county in ("19001", "19003"):
        for year in (2023, 2024):
            truth = float(year - 1900)
            rows.append(
                {
                    "dataset": "ia_corn",
                    "model": "ridge",
                    "seed": 11,
                    "scheme": name,
                    "row_id": f"{county}_{year}",
                    "county_fips": county,
                    "year": year,
                    "year_stratum": "ordinary" if year == 2023 else "disaster",
                    "yield": truth,
                    "prediction": truth + prediction_offset,
                    "baseline_climatology": truth + 2,
                    "baseline_trend_extrapolation": truth + 3,
                    "baseline_spatial_nearest_neighbor": truth + 4,
                }
            )
    return pd.DataFrame(rows)


def test_pooled_summary_and_three_contrasts() -> None:
    predictions = pd.concat(
        [
            _scheme("S0_MATCHED_TO_S1", 0.0),
            _scheme("S1", 1.0),
            _scheme("S2", 2.0),
            _scheme("S2_MATCHED_TO_S3", 1.0),
            _scheme("S3", 3.0),
        ],
        ignore_index=True,
    )
    summary = pooled_oof_summary(predictions)
    assert len(summary) == 5
    contrasts = sequential_contrast_summary(predictions, replicates=100)
    assert set(contrasts["contrast"]) == {
        "split_contrast",
        "trend_contrast",
        "spatial_contrast",
    }
    assert (contrasts["point_mse_difference"] > 0).all()
    strata = year_strata_summary(predictions, replicates=100)
    assert set(strata["year_stratum"]) == {"ordinary", "disaster"}


def test_paired_bootstrap_rejects_noncommon_rows() -> None:
    reference = _scheme("S1", 0.0)
    comparison = _scheme("S2", 1.0).iloc[:-1]
    try:
        paired_county_bootstrap_mse_difference(
            reference,
            comparison,
            replicates=10,
            seed=1,
        )
    except ValueError as exc:
        assert "identical" in str(exc)
    else:
        raise AssertionError("noncommon rows must fail")


def test_missingness_manifest_freezes_all_four_subsets() -> None:
    rows = []
    for county in ("19001", "19003"):
        for year in range(2000, 2025):
            if county == "19003" and year == 2024:
                continue
            rows.append(
                {
                    "state_alpha": "IA",
                    "crop": "corn",
                    "county_fips": county,
                    "year": year,
                    "row_id": f"IA_corn_{county}_{year}",
                }
            )
    manifest = missingness_subset_manifest(pd.DataFrame(rows))
    subsets = manifest["panels"]["ia_corn"]["subsets"]
    assert set(subsets) == {
        "complete_counties_within_crop_state",
        "balanced_prefix_where_supported",
        "minimum_county_observations_15",
        "minimum_county_observations_20",
    }
    assert subsets["complete_counties_within_crop_state"]["county_count"] == 1
