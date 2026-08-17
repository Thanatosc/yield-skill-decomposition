"""Formal Phase 2 work-unit planning and single-fold execution."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.blocking import (
    SplitFold,
    assert_fold_partition,
    s0_random_crossfit,
    s1_leave_one_year_out,
    s1b_rolling_origin,
    s2_fold_local_detrend,
    s3_joint_year_spatial_block,
    state_transfer_year_folds,
)
from src.detrend.trend import fit_trend_model
from src.models.baselines import (
    fit_fold_matched_climatology,
    fit_fold_matched_spatial_nearest_neighbor,
    fit_fold_matched_trend_extrapolation,
)
from src.models.metrics import oof_metrics
from src.models.phase2 import MODEL_NAMES, tune_and_fit_predict


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def build_scheme_folds(panel: pd.DataFrame, seed: int) -> dict[str, list[SplitFold]]:
    """Build primary within-state crop-panel folds only."""

    return {
        "S0": s0_random_crossfit(panel, n_splits=5, seed=seed),
        "S1": s1_leave_one_year_out(panel),
        "S1b": s1b_rolling_origin(panel, test_years=list(range(2010, 2025)), minimum_training_years=10),
        "S2": s2_fold_local_detrend(panel),
        "S3": s3_joint_year_spatial_block(panel, spatial_column="ag_district"),
    }


def _year_stratified_sample(
    panel: pd.DataFrame,
    candidates: np.ndarray,
    sample_size: int,
    *,
    seed: int,
) -> np.ndarray:
    """Sample original row positions while preserving candidate year shares."""

    candidates = np.asarray(candidates, dtype=int)
    if sample_size < 0 or sample_size > len(candidates):
        raise ValueError("invalid matched training sample size")
    if sample_size == 0:
        return np.asarray([], dtype=int)
    if sample_size == len(candidates):
        return np.sort(candidates)
    years = panel.iloc[candidates]["year"].astype(int).to_numpy()
    rng = np.random.default_rng(int(seed))
    selected: list[int] = []
    groups = {year: candidates[np.flatnonzero(years == year)] for year in sorted(set(years.tolist()))}
    allocations = {
        year: int(np.floor(sample_size * len(values) / len(candidates)))
        for year, values in groups.items()
    }
    remaining = sample_size - sum(allocations.values())
    ranking = sorted(
        groups,
        key=lambda year: (
            -(sample_size * len(groups[year]) / len(candidates) - allocations[year]),
            year,
        ),
    )
    for year in ranking[:remaining]:
        allocations[year] += 1
    for year, values in groups.items():
        take = allocations[year]
        if take:
            selected.extend(rng.choice(values, size=take, replace=False).tolist())
    if len(selected) != sample_size:
        raise AssertionError("matched training fold did not reach requested size")
    return np.asarray(sorted(selected), dtype=int)


def s0_matched_to_s1_folds(
    panel: pd.DataFrame,
    *,
    seed: int,
    s1_folds: Sequence[SplitFold],
) -> list[SplitFold]:
    """Random-interpolation companion with S1 row counts and OOF test rows."""

    s1_by_year = {int(fold.metadata["held_out_year"]): fold for fold in s1_folds}
    years = panel["year"].astype(int).to_numpy()
    minimum_year_rows = int(panel.groupby("year", sort=True).size().min())
    group_count = min(5, minimum_year_rows)
    if group_count < 2:
        raise ValueError("S0 matched folds require at least two rows in every year")
    group_by_row = np.empty(len(panel), dtype=int)
    rng = np.random.default_rng(int(seed))
    for positions in panel.groupby("year", sort=True).indices.values():
        shuffled = np.asarray(positions, dtype=int).copy()
        rng.shuffle(shuffled)
        for group, rows in enumerate(np.array_split(shuffled, group_count)):
            group_by_row[rows] = group

    folds: list[SplitFold] = []
    all_positions = np.arange(len(panel), dtype=int)
    for year in sorted(s1_by_year):
        reference = s1_by_year[year]
        for group in range(group_count):
            test = np.flatnonzero((years == year) & (group_by_row == group))
            if len(test) == 0:
                continue
            mandatory = np.flatnonzero((years == year) & (group_by_row != group))
            if len(mandatory) > reference.train_size:
                raise ValueError(
                    "S0 interpolation rows exceed the S1 matched training size"
                )
            excluded = np.union1d(test, mandatory)
            candidates = np.setdiff1d(all_positions, excluded, assume_unique=True)
            sampled = _year_stratified_sample(
                panel,
                candidates,
                reference.train_size - len(mandatory),
                seed=seed + 1000 + (year - int(years.min())) * group_count + group,
            )
            train = tuple(sorted(np.concatenate([mandatory, sampled]).tolist()))
            folds.append(
                SplitFold(
                    "S0_MATCHED_TO_S1",
                    f"S0m_year_{year}_group_{group + 1:02d}",
                    train,
                    tuple(test.tolist()),
                    {
                        "matching_target": reference.fold_id,
                        "held_out_test_year": year,
                        "random_test_group": group + 1,
                        "random_test_group_count": group_count,
                        "requested_training_size": reference.train_size,
                        "actual_training_size": len(train),
                        "same_year_non_test_rows_forced_into_train": True,
                        "same_oof_test_rows_as_s1_collection": True,
                        "target_transform": "raw_yield",
                        "seed": int(seed),
                    },
                )
            )
    assert_fold_partition(folds, len(panel))
    return folds


def s2_matched_to_s3_folds(
    panel: pd.DataFrame,
    *,
    seed: int,
    s3_folds: Sequence[SplitFold],
) -> list[SplitFold]:
    """Temporal-extrapolation companion for S3 with matched train/test sizes."""

    years = panel["year"].astype(int).to_numpy()
    folds = []
    for number, reference in enumerate(s3_folds):
        held_out_year = int(reference.metadata["held_out_year"])
        candidates = np.flatnonzero(years != held_out_year)
        selected = _year_stratified_sample(
            panel,
            candidates,
            reference.train_size,
            seed=seed + 20000 + number,
        )
        folds.append(
            SplitFold(
                "S2_MATCHED_TO_S3",
                reference.fold_id.replace("S3_", "S2m_"),
                tuple(selected.tolist()),
                reference.test_index,
                {
                    "matching_target": reference.fold_id,
                    "held_out_year": held_out_year,
                    "test_spatial_block": reference.metadata[
                        "held_out_spatial_block"
                    ],
                    "requested_training_size": reference.train_size,
                    "actual_training_size": len(selected),
                    "same_test_rows": True,
                    "held_out_year_excluded_globally": True,
                    "test_spatial_block_history_allowed": True,
                    "target_transform": "county_linear_anomaly",
                    "trend_fit_scope": "outer_train_only",
                    "seed": int(seed),
                },
            )
        )
    assert_fold_partition(folds, len(panel))
    return folds


def matched_training_fold(
    panel: pd.DataFrame,
    reference_fold: SplitFold,
    *,
    scheme: str,
    seed: int,
) -> SplitFold:
    """Compatibility wrapper for a single S2-to-S3 matched fold."""

    if scheme != "S2_MATCHED_TO_S3":
        raise ValueError(
            "S0_MATCHED_TO_S1 is a fold collection; use s0_matched_to_s1_folds"
        )
    years = panel["year"].astype(int).to_numpy()
    held_out_year = int(reference_fold.metadata["held_out_year"])
    candidates = np.flatnonzero(years != held_out_year)
    selected = _year_stratified_sample(
        panel,
        candidates,
        reference_fold.train_size,
        seed=seed,
    )
    return SplitFold(
        scheme,
        reference_fold.fold_id.replace("S3_", "S2m_"),
        tuple(selected.tolist()),
        reference_fold.test_index,
        {
            "matching_target": reference_fold.fold_id,
            "held_out_year": held_out_year,
            "test_spatial_block": reference_fold.metadata[
                "held_out_spatial_block"
            ],
            "requested_training_size": reference_fold.train_size,
            "actual_training_size": len(selected),
            "same_test_rows": True,
            "held_out_year_excluded_globally": True,
            "test_spatial_block_history_allowed": True,
            "target_transform": "county_linear_anomaly",
            "trend_fit_scope": "outer_train_only",
            "seed": int(seed),
        },
    )


def phase2_panel_sets(
    panel: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Split the complete table into four primary and two transfer datasets."""

    required = {"state_alpha", "crop"}
    missing = sorted(required - set(panel))
    if missing:
        raise ValueError(f"Phase 2 panel is missing dataset columns: {missing}")
    if panel.empty or panel[list(required)].isna().any().any():
        raise ValueError("Phase 2 dataset panel must be non-empty and complete")
    working = panel.copy()
    working["state_alpha"] = working["state_alpha"].astype(str).str.upper()
    working["crop"] = working["crop"].astype(str).str.lower()
    states = sorted(working["state_alpha"].unique().tolist())
    crops = sorted(working["crop"].unique().tolist())
    if states != ["IA", "IL"] or crops != ["corn", "soybeans"]:
        raise ValueError(
            "formal Phase 2 requires exactly IA/IL and corn/soybeans before splitting"
        )
    primary = {
        f"{state.lower()}_{crop}": rows.reset_index(drop=True)
        for (state, crop), rows in working.groupby(
            ["state_alpha", "crop"], sort=True
        )
    }
    transfer = {
        f"{crop}_state_transfer": rows.reset_index(drop=True)
        for crop, rows in working.groupby("crop", sort=True)
    }
    if len(primary) != 4 or len(transfer) != 2:
        raise AssertionError("Phase 2 dataset partition did not produce 4 + 2 panels")
    return primary, transfer


def _validate_primary_panel(dataset: str, panel: pd.DataFrame) -> None:
    if panel["state_alpha"].astype(str).str.upper().nunique() != 1:
        raise ValueError(f"primary dataset mixes states: {dataset}")
    if panel["crop"].astype(str).str.lower().nunique() != 1:
        raise ValueError(f"primary dataset mixes crops: {dataset}")


def _validate_transfer_panel(dataset: str, panel: pd.DataFrame) -> None:
    if set(panel["state_alpha"].astype(str).str.upper()) != {"IA", "IL"}:
        raise ValueError(f"state-transfer dataset must contain IA and IL: {dataset}")
    if panel["crop"].astype(str).str.lower().nunique() != 1:
        raise ValueError(f"state-transfer dataset mixes crops: {dataset}")
def formal_model_units(
    primary_panel_by_dataset: Mapping[str, pd.DataFrame],
    *,
    seeds: Sequence[int],
    state_transfer_panel_by_dataset: Mapping[str, pd.DataFrame] | None = None,
) -> list[dict[str, Any]]:
    """Plan primary within-state units plus crop-specific state transfer units."""

    if state_transfer_panel_by_dataset is None:
        by_crop: dict[str, list[pd.DataFrame]] = {}
        for dataset, panel in primary_panel_by_dataset.items():
            _validate_primary_panel(dataset, panel)
            crop = str(panel["crop"].iloc[0]).lower()
            by_crop.setdefault(crop, []).append(panel)
        state_transfer_panel_by_dataset = {
            f"{crop}_state_transfer": pd.concat(frames, ignore_index=True)
            for crop, frames in by_crop.items()
            if set(
                pd.concat(frames, ignore_index=True)["state_alpha"]
                .astype(str)
                .str.upper()
            )
            == {"IA", "IL"}
        }
    units = []
    for dataset, panel in sorted(primary_panel_by_dataset.items()):
        _validate_primary_panel(dataset, panel)
        for seed in seeds:
            folds_by_scheme = build_scheme_folds(panel, int(seed))
            folds_by_scheme["S0_MATCHED_TO_S1"] = s0_matched_to_s1_folds(
                panel,
                seed=int(seed),
                s1_folds=folds_by_scheme["S1"],
            )
            folds_by_scheme["S2_MATCHED_TO_S3"] = s2_matched_to_s3_folds(
                panel,
                seed=int(seed),
                s3_folds=folds_by_scheme["S3"],
            )
            for scheme, folds in folds_by_scheme.items():
                for model in MODEL_NAMES:
                    for fold in folds:
                        units.append(
                            {
                                "unit_id": f"{dataset}__{model}__seed_{seed}__{scheme}__{fold.fold_id}",
                                "dataset": dataset,
                                "model": model,
                                "seed": int(seed),
                                "scheme": scheme,
                                "dataset_scope": "single_state_single_crop",
                                "fold": fold.as_dict(),
                            }
                        )
    for dataset, panel in sorted(state_transfer_panel_by_dataset.items()):
        _validate_transfer_panel(dataset, panel)
        for seed in seeds:
            for model in MODEL_NAMES:
                for fold in state_transfer_year_folds(panel):
                    units.append(
                        {
                            "unit_id": (
                                f"{dataset}__{model}__seed_{seed}__"
                                f"STATE_TRANSFER__{fold.fold_id}"
                            ),
                            "dataset": dataset,
                            "model": model,
                            "seed": int(seed),
                            "scheme": "STATE_TRANSFER",
                            "dataset_scope": "two_state_single_crop",
                            "fold": fold.as_dict(),
                        }
                    )
    return units


def formal_missingness_units(
    panel: pd.DataFrame,
    subset_manifest: Mapping[str, Any],
    *,
    models: Sequence[str],
    seeds: Sequence[int],
    schemes: Sequence[str],
) -> list[dict[str, Any]]:
    """Plan the separately frozen missing-target sensitivity matrix."""

    units, _ = build_formal_missingness_plan(
        panel,
        subset_manifest,
        models=models,
        seeds=seeds,
        schemes=schemes,
    )
    return units


def build_formal_missingness_plan(
    panel: pd.DataFrame,
    subset_manifest: Mapping[str, Any],
    *,
    models: Sequence[str],
    seeds: Sequence[int],
    schemes: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, pd.DataFrame]]:
    """Return units and their unique subset panels from one deterministic pass."""

    unknown_models = sorted(set(models) - set(MODEL_NAMES))
    if unknown_models:
        raise ValueError(f"unknown missingness sensitivity models: {unknown_models}")
    permitted_schemes = {
        "S0_MATCHED_TO_S1",
        "S1",
        "S2",
        "S2_MATCHED_TO_S3",
        "S3",
    }
    unknown_schemes = sorted(set(schemes) - permitted_schemes)
    if unknown_schemes:
        raise ValueError(f"unknown missingness sensitivity schemes: {unknown_schemes}")
    primary, _ = phase2_panel_sets(panel)
    rows_by_id = panel.set_index("row_id", drop=False)
    planned: list[dict[str, Any]] = []
    subset_panels: dict[str, pd.DataFrame] = {}
    for dataset, primary_panel in sorted(primary.items()):
        panel_manifest = (subset_manifest.get("panels") or {}).get(dataset)
        if not panel_manifest:
            raise ValueError(f"missing subset manifest panel: {dataset}")
        seen_row_sets = {frozenset(primary_panel["row_id"].astype(str))}
        for subset_name, detail in sorted(panel_manifest["subsets"].items()):
            row_ids = frozenset(str(value) for value in detail["row_ids"])
            if row_ids in seen_row_sets:
                continue
            seen_row_sets.add(row_ids)
            subset = rows_by_id.loc[sorted(row_ids)].reset_index(drop=True)
            sensitivity_dataset = f"{dataset}__missingness__{subset_name}"
            subset_panels[sensitivity_dataset] = subset
            for seed in seeds:
                s1_folds = s1_leave_one_year_out(subset)
                s3_folds = s3_joint_year_spatial_block(
                    subset, spatial_column="ag_district"
                )
                folds_by_scheme = {
                    "S0_MATCHED_TO_S1": s0_matched_to_s1_folds(
                        subset, seed=int(seed), s1_folds=s1_folds
                    ),
                    "S1": s1_folds,
                    "S2": s2_fold_local_detrend(subset),
                    "S2_MATCHED_TO_S3": s2_matched_to_s3_folds(
                        subset, seed=int(seed), s3_folds=s3_folds
                    ),
                    "S3": s3_folds,
                }
                for model in models:
                    for scheme in schemes:
                        for fold in folds_by_scheme[scheme]:
                            planned.append(
                                {
                                    "unit_id": (
                                        f"{sensitivity_dataset}__{model}__seed_{seed}__"
                                        f"{scheme}__{fold.fold_id}"
                                    ),
                                    "dataset": sensitivity_dataset,
                                    "source_dataset": dataset,
                                    "subset_name": subset_name,
                                    "model": str(model),
                                    "seed": int(seed),
                                    "scheme": scheme,
                                    "dataset_scope": "missingness_sensitivity",
                                    "fold": fold.as_dict(),
                                }
                            )
    return planned, subset_panels


def missingness_panel_sets(
    panel: pd.DataFrame,
    subset_manifest: Mapping[str, Any],
) -> dict[str, pd.DataFrame]:
    """Materialize each unique non-primary missingness subset by planned dataset id."""

    primary, _ = phase2_panel_sets(panel)
    rows_by_id = panel.set_index("row_id", drop=False)
    output: dict[str, pd.DataFrame] = {}
    for dataset, primary_panel in sorted(primary.items()):
        panel_manifest = (subset_manifest.get("panels") or {}).get(dataset)
        if not panel_manifest:
            raise ValueError(f"missing subset manifest panel: {dataset}")
        seen_row_sets = {frozenset(primary_panel["row_id"].astype(str))}
        for subset_name, detail in sorted(panel_manifest["subsets"].items()):
            row_ids = frozenset(str(value) for value in detail["row_ids"])
            if row_ids in seen_row_sets:
                continue
            seen_row_sets.add(row_ids)
            output[f"{dataset}__missingness__{subset_name}"] = rows_by_id.loc[
                sorted(row_ids)
            ].reset_index(drop=True)
    return output


def _sample_validation_values(values: Sequence[Any], maximum: int) -> list[Any]:
    unique = sorted(set(values))
    if len(unique) <= maximum:
        return unique
    positions = np.linspace(0, len(unique) - 1, maximum)
    return [unique[round(position)] for position in positions]


def _inner_folds(
    train: pd.DataFrame,
    scheme: str,
    seed: int,
    maximum: int = 3,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Mirror each outer information set while tuning on outer-train rows only."""

    if maximum < 2:
        raise ValueError("inner tuning requires at least two folds")
    years = train["year"].astype(int).to_numpy()
    if scheme in {"S0", "S0_MATCHED_TO_S1"}:
        minimum_year_rows = int(pd.Series(years).value_counts().min())
        n_splits = min(maximum, minimum_year_rows)
        if n_splits < 2:
            raise ValueError("year-stratified inner tuning requires two rows per year")
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
        return [
            (inner_train.astype(int), validation.astype(int), f"inner_random_{number:02d}")
            for number, (inner_train, validation) in enumerate(
                splitter.split(np.zeros(len(train)), years), start=1
            )
        ]
    if scheme in {"S1", "S2", "S2_MATCHED_TO_S3", "STATE_TRANSFER"}:
        validation_years = _sample_validation_values(years.tolist(), maximum)
        return [
            (
                np.flatnonzero(years != validation_year),
                np.flatnonzero(years == validation_year),
                f"inner_year_{validation_year}",
            )
            for validation_year in validation_years
            if np.any(years != validation_year) and np.any(years == validation_year)
        ]
    if scheme == "S1b":
        validation_years = sorted(set(years.tolist()))[-maximum:]
        return [
            (
                np.flatnonzero(years < validation_year),
                np.flatnonzero(years == validation_year),
                f"inner_rolling_year_{validation_year}",
            )
            for validation_year in validation_years
            if np.any(years < validation_year) and np.any(years == validation_year)
        ]
    if scheme == "S3":
        blocks = train["ag_district"].astype(str).to_numpy()
        cells = _sample_validation_values(
            list(zip(years.tolist(), blocks.tolist(), strict=True)), maximum
        )
        return [
            (
                np.flatnonzero((years != year) & (blocks != block)),
                np.flatnonzero((years == year) & (blocks == block)),
                f"inner_year_{year}_block_{block}",
            )
            for year, block in cells
            if np.any((years != year) & (blocks != block))
            and np.any((years == year) & (blocks == block))
        ]
    raise ValueError(f"unsupported formal inner-tuning scheme: {scheme}")


def fold_local_year_strata(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.Series, dict[str, Any]]:
    """Label test years from outer-train-only detrended year anomalies."""

    trend = fit_trend_model(train)
    working = train[["year"]].copy()
    working["anomaly"] = trend.transform(train)
    training_year_anomaly = working.groupby("year", sort=True)["anomaly"].mean()
    lower = float(training_year_anomaly.quantile(0.10))
    upper = float(training_year_anomaly.quantile(0.90))
    test_frame = test[["year"]].copy()
    test_frame["anomaly"] = (
        test["yield"].to_numpy(dtype=float) - trend.predict_trend(test)
    )
    test_year_anomaly = test_frame.groupby("year", sort=True)["anomaly"].mean()
    labels = test["year"].astype(int).map(
        {
            int(year): (
                "disaster"
                if anomaly < lower
                else "bumper"
                if anomaly > upper
                else "ordinary"
            )
            for year, anomaly in test_year_anomaly.items()
        }
    )
    return labels, {
        "fit_scope": "outer_train_only",
        "definition": "mean_county_detrended_yield_anomaly_by_year",
        "training_year_count": len(training_year_anomaly),
        "training_year_anomaly_p10": lower,
        "training_year_anomaly_p90": upper,
        "test_year_anomaly": {
            str(int(year)): float(value) for year, value in test_year_anomaly.items()
        },
    }


def execute_formal_fold_unit(
    panel: pd.DataFrame,
    unit: Mapping[str, Any],
    *,
    feature_columns: Sequence[str],
    implementation: Mapping[str, Any],
    output: Path,
) -> tuple[Path, str]:
    fold = SplitFold(
        str(unit["fold"].get("scheme") or unit["scheme"]),
        str(unit["fold"]["fold_id"]),
        tuple(unit["fold"]["train_index"]),
        tuple(unit["fold"]["test_index"]),
        dict(unit["fold"]["metadata"]),
    )
    train = panel.iloc[list(fold.train_index)].copy()
    test = panel.iloc[list(fold.test_index)].copy()
    detrend = str(unit["scheme"]) in {
        "S2",
        "S3",
        "S2_MATCHED_TO_S3",
        "STATE_TRANSFER",
    }
    inner_folds = _inner_folds(
        train,
        str(unit["scheme"]),
        int(unit["seed"]),
        int(implementation["tuning"]["inner_folds"]),
    )
    prediction, tuning = tune_and_fit_predict(
        str(unit["model"]),
        int(unit["seed"]),
        train,
        test,
        feature_columns,
        implementation,
        inner_folds,
        detrend=detrend,
    )
    tuning["outer_scheme"] = str(unit["scheme"])
    tuning["inner_fold_ids"] = [fold_id for _, _, fold_id in inner_folds]
    baselines = {
        "climatology": fit_fold_matched_climatology(train, spatial_column="ag_district").predict(test),
        "trend_extrapolation": fit_fold_matched_trend_extrapolation(train).predict(test),
        "spatial_nearest_neighbor": fit_fold_matched_spatial_nearest_neighbor(train).predict(test),
    }
    rows = test[["row_id", "county_fips", "state_alpha", "crop", "year", "ag_district", "yield"]].copy()
    year_stratum, year_strata_audit = fold_local_year_strata(train, test)
    rows["year_stratum"] = year_stratum.to_numpy()
    rows["prediction"] = prediction
    for name, values in baselines.items():
        rows[f"baseline_{name}"] = values
    payload = {
        "format": "phase2-formal-fold-v1",
        "unit": dict(unit),
        "tuning": tuning,
        "metrics": oof_metrics(rows["yield"], prediction),
        "baseline_metrics": {name: oof_metrics(rows["yield"], values) for name, values in baselines.items()},
        "year_strata_audit": year_strata_audit,
        "rows": rows.to_dict(orient="records"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite formal fold artifact: {output}")
    temporary = output.with_suffix(output.suffix + ".tmp")
    if output.suffix == ".gz":
        with gzip.open(temporary, "wt", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
    else:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    os.replace(temporary, output)
    return output, sha256_file(output)
