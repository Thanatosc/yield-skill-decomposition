"""Post-run analysis for pooled Phase 2 OOF predictions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.models.metrics import oof_metrics, weather_skill

BASELINE_COLUMNS = (
    "baseline_climatology",
    "baseline_trend_extrapolation",
    "baseline_spatial_nearest_neighbor",
)


def pooled_oof_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    """Recompute metrics after pooling all fold rows for each frozen scheme."""

    required = {
        "dataset",
        "model",
        "seed",
        "scheme",
        "row_id",
        "yield",
        "prediction",
        *BASELINE_COLUMNS,
    }
    missing = sorted(required - set(predictions))
    if missing:
        raise ValueError(f"OOF table is missing columns: {missing}")
    rows: list[dict[str, Any]] = []
    keys = ["dataset", "model", "seed", "scheme"]
    for identity, group in predictions.groupby(keys, sort=True):
        if group["row_id"].duplicated().any() and str(identity[3]) != "S1b":
            raise ValueError(f"non-rolling OOF rows are duplicated: {identity}")
        record = dict(zip(keys, identity, strict=True))
        record.update(oof_metrics(group["yield"], group["prediction"]))
        for column in BASELINE_COLUMNS:
            metrics = oof_metrics(group["yield"], group[column])
            for metric, value in metrics.items():
                record[f"{column}_{metric}"] = value
        if record["scheme"] == "S3":
            record["weather_skill"] = weather_skill(
                float(record["mse"]),
                float(record["baseline_climatology_mse"]),
            )
        else:
            record["weather_skill"] = None
        rows.append(record)
    return pd.DataFrame(rows)


def paired_county_bootstrap_mse_difference(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """Paired county-cluster bootstrap for raw MSE(comparison)-MSE(reference)."""

    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    columns = ["row_id", "county_fips", "yield", "prediction"]
    merged = reference[columns].merge(
        comparison[columns],
        on=["row_id", "county_fips", "yield"],
        suffixes=("_reference", "_comparison"),
        validate="one_to_one",
    )
    if len(merged) != len(reference) or len(merged) != len(comparison):
        raise ValueError("paired contrast rows are not identical")
    merged["sse_reference"] = (
        merged["prediction_reference"].to_numpy(float) - merged["yield"].to_numpy(float)
    ) ** 2
    merged["sse_comparison"] = (
        merged["prediction_comparison"].to_numpy(float) - merged["yield"].to_numpy(float)
    ) ** 2
    cluster = merged.groupby("county_fips", sort=True).agg(
        n=("row_id", "size"),
        sse_reference=("sse_reference", "sum"),
        sse_comparison=("sse_comparison", "sum"),
    )
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(0, len(cluster), size=(replicates, len(cluster)))
    counts = cluster["n"].to_numpy(float)[sampled].sum(axis=1)
    reference_mse = cluster["sse_reference"].to_numpy(float)[sampled].sum(axis=1) / counts
    comparison_mse = cluster["sse_comparison"].to_numpy(float)[sampled].sum(axis=1) / counts
    differences = comparison_mse - reference_mse
    point = float(
        np.mean(
            (merged["prediction_comparison"] - merged["yield"]) ** 2
            - (merged["prediction_reference"] - merged["yield"]) ** 2
        )
    )
    return {
        "unit": "county",
        "replicates": int(replicates),
        "point_mse_difference": point,
        "lower_95": float(np.quantile(differences, 0.025)),
        "median": float(np.quantile(differences, 0.5)),
        "upper_95": float(np.quantile(differences, 0.975)),
        "county_count": len(cluster),
        "row_count": len(merged),
    }


def sequential_contrast_summary(
    predictions: pd.DataFrame,
    *,
    replicates: int = 2000,
    seed_offset: int = 200000,
) -> pd.DataFrame:
    """Compute the three preregistered paired contrasts on common OOF rows."""

    pairs = (
        ("split_contrast", "S0_MATCHED_TO_S1", "S1"),
        ("trend_contrast", "S1", "S2"),
        ("spatial_contrast", "S2_MATCHED_TO_S3", "S3"),
    )
    rows: list[dict[str, Any]] = []
    keys = ["dataset", "model", "seed"]
    primary = predictions[predictions["scheme"] != "STATE_TRANSFER"]
    for identity, group in primary.groupby(keys, sort=True):
        by_scheme = {name: frame for name, frame in group.groupby("scheme", sort=False)}
        for number, (contrast, reference_name, comparison_name) in enumerate(pairs):
            if reference_name not in by_scheme or comparison_name not in by_scheme:
                raise ValueError(f"missing paired contrast schemes for {identity}: {contrast}")
            result = paired_county_bootstrap_mse_difference(
                by_scheme[reference_name],
                by_scheme[comparison_name],
                replicates=replicates,
                seed=seed_offset + int(identity[2]) * 100 + number,
            )
            rows.append(
                {
                    **dict(zip(keys, identity, strict=True)),
                    "contrast": contrast,
                    "reference_scheme": reference_name,
                    "comparison_scheme": comparison_name,
                    **result,
                }
            )
    return pd.DataFrame(rows)


def year_strata_summary(
    predictions: pd.DataFrame,
    *,
    replicates: int = 2000,
    seed_offset: int = 300000,
) -> pd.DataFrame:
    """Describe disaster/ordinary/bumper OOF skill with county-cluster intervals."""

    required = {
        "dataset",
        "model",
        "seed",
        "scheme",
        "year_stratum",
        "county_fips",
        "yield",
        "prediction",
    }
    missing = sorted(required - set(predictions))
    if missing:
        raise ValueError(f"year-strata OOF table is missing columns: {missing}")
    rows: list[dict[str, Any]] = []
    keys = ["dataset", "model", "seed", "scheme", "year_stratum"]
    for number, (identity, group) in enumerate(predictions.groupby(keys, sort=True)):
        if group.empty:
            continue
        point = oof_metrics(group["yield"], group["prediction"])
        group = group.copy()
        group["sse"] = (group["prediction"] - group["yield"]) ** 2
        cluster = group.groupby("county_fips", sort=True).agg(n=("yield", "size"), sse=("sse", "sum"))
        rng = np.random.default_rng(seed_offset + number)
        sampled = rng.integers(0, len(cluster), size=(replicates, len(cluster)))
        counts = cluster["n"].to_numpy(float)[sampled].sum(axis=1)
        boot_mse = cluster["sse"].to_numpy(float)[sampled].sum(axis=1) / counts
        rows.append(
            {
                **dict(zip(keys, identity, strict=True)),
                **point,
                "county_count": len(cluster),
                "year_count": int(group["year"].nunique()) if "year" in group else None,
                "mse_lower_95": float(np.quantile(boot_mse, 0.025)),
                "mse_median": float(np.quantile(boot_mse, 0.5)),
                "mse_upper_95": float(np.quantile(boot_mse, 0.975)),
                "bootstrap_replicates": int(replicates),
                "bootstrap_unit": "county",
            }
        )
    return pd.DataFrame(rows)


def missingness_subset_manifest(panel: pd.DataFrame) -> dict[str, Any]:
    """Freeze row membership for the four preregistered target-missingness subsets."""

    required = {"state_alpha", "crop", "county_fips", "year", "row_id"}
    missing = sorted(required - set(panel))
    if missing:
        raise ValueError(f"panel is missing columns for missingness subsets: {missing}")
    output: dict[str, Any] = {"format": "phase2-missingness-subsets-v1", "panels": {}}
    for (state, crop), group in panel.groupby(["state_alpha", "crop"], sort=True):
        years = sorted(group["year"].astype(int).unique().tolist())
        counts = group.groupby("county_fips")["year"].nunique()
        counties = sorted(group["county_fips"].astype(str).unique().tolist())
        prefix_end: int | None = None
        for year in years:
            expected = year - years[0] + 1
            prefix = group[group["year"].between(years[0], year)]
            if len(prefix) == len(counties) * expected and prefix.groupby("county_fips")["year"].nunique().eq(expected).all():
                prefix_end = year
            else:
                break
        complete = sorted(counts[counts == len(years)].index.astype(str).tolist())
        minimum_15 = sorted(counts[counts >= 15].index.astype(str).tolist())
        minimum_20 = sorted(counts[counts >= 20].index.astype(str).tolist())
        subsets = {
            "complete_counties_within_crop_state": group["county_fips"].isin(complete),
            "balanced_prefix_where_supported": group["year"].between(years[0], prefix_end) if prefix_end is not None else pd.Series(False, index=group.index),
            "minimum_county_observations_15": group["county_fips"].isin(minimum_15),
            "minimum_county_observations_20": group["county_fips"].isin(minimum_20),
        }
        output["panels"][f"{state.lower()}_{crop}"] = {
            "year_range": [years[0], years[-1]],
            "balanced_prefix": [years[0], prefix_end] if prefix_end is not None else None,
            "subsets": {
                name: {
                    "row_count": int(mask.sum()),
                    "county_count": int(group.loc[mask, "county_fips"].nunique()),
                    "row_ids": sorted(group.loc[mask, "row_id"].astype(str).tolist()),
                }
                for name, mask in subsets.items()
            },
        }
    return output


def direction_conflicts(
    primary: Mapping[tuple[str, str, int, str], float],
    sensitivities: Sequence[Mapping[tuple[str, str, int, str], float]],
) -> list[dict[str, Any]]:
    """Return sign changes without claiming missingness is causal or MCAR."""

    conflicts: list[dict[str, Any]] = []
    for number, sensitivity in enumerate(sensitivities):
        for key, primary_value in primary.items():
            if key not in sensitivity:
                continue
            if np.sign(float(primary_value)) != np.sign(float(sensitivity[key])):
                conflicts.append(
                    {
                        "sensitivity_number": number,
                        "identity": list(key),
                        "primary_direction": int(np.sign(float(primary_value))),
                        "sensitivity_direction": int(np.sign(float(sensitivity[key]))),
                    }
                )
    return conflicts
