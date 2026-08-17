"""Run the frozen Phase 1 Iowa corn Kill Test and write auditable outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost
import yaml

from src.blocking import (
    SplitFold,
    assert_fold_partition,
    s0_random_crossfit,
    s1_leave_one_year_out,
    s1b_rolling_origin,
    s2_fold_local_detrend,
    s3_joint_year_spatial_block,
)
from src.features import build_phase1_panel
from src.models.baselines import (
    fit_fold_matched_climatology,
    fit_fold_matched_spatial_nearest_neighbor,
    fit_fold_matched_trend_extrapolation,
)
from src.models.metrics import oof_metrics, relative_mse_gap
from src.models.phase1 import tune_and_fit_predict


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"configuration must be an object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def atomic_replace_directory(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing result directory: {destination}")
    source.replace(destination)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def log(message: str, log_path: Path) -> None:
    timestamp = datetime.now(UTC).isoformat()
    rendered = f"[{timestamp}] {message}"
    print(rendered, flush=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(rendered + "\n")


def feature_columns(manifest: Mapping[str, Any]) -> list[str]:
    return [str(value) for value in manifest["feature_columns"]]


def panel_subsets(project_root: Path, panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    audit = json.loads(
        (project_root / "results" / "phase0" / "data" / "usda_nass_iowa_missingness_audit.json").read_text(
            encoding="utf-8"
        )
    )
    complete = {str(value) for value in audit["complete_counties"]}
    prefix_start, prefix_end = (int(value) for value in audit["balanced_prefix_window"])
    return {
        "primary": panel.copy().reset_index(drop=True),
        "complete_counties_all_years": panel[panel["county_fips"].isin(complete)]
        .copy()
        .reset_index(drop=True),
        "balanced_prefix_all_counties": panel[panel["year"].between(prefix_start, prefix_end)]
        .copy()
        .reset_index(drop=True),
    }


def _sample_stratified_positions(
    candidates: pd.DataFrame,
    sample_size: int,
    seed: int,
) -> np.ndarray:
    if sample_size == 0:
        return np.array([], dtype=int)
    if sample_size < 0 or sample_size > len(candidates):
        raise ValueError("invalid matched training sample size")
    if sample_size == len(candidates):
        return np.arange(len(candidates), dtype=int)
    rng = np.random.default_rng(seed)
    groups = {
        int(year): np.asarray(positions, dtype=int)
        for year, positions in candidates.groupby("year", sort=True).indices.items()
    }
    allocations = {
        year: int(np.floor(sample_size * len(positions) / len(candidates)))
        for year, positions in groups.items()
    }
    remaining = sample_size - sum(allocations.values())
    remainders = sorted(
        groups,
        key=lambda year: (
            -(sample_size * len(groups[year]) / len(candidates) - allocations[year]),
            year,
        ),
    )
    for year in remainders[:remaining]:
        allocations[year] += 1
    selected: list[int] = []
    for year in sorted(groups):
        positions = groups[year]
        take = allocations[year]
        if take:
            selected.extend(rng.choice(positions, size=take, replace=False).tolist())
    if len(selected) != sample_size:
        raise AssertionError("stratified sample allocation did not reach requested size")
    return np.asarray(sorted(selected), dtype=int)


def s0_matched_to_s1(panel: pd.DataFrame, seed: int, s1_folds: Sequence[SplitFold]) -> list[SplitFold]:
    s1_by_year = {int(fold.metadata["held_out_year"]): fold for fold in s1_folds}
    rng = np.random.default_rng(seed)
    group_by_row = np.empty(len(panel), dtype=int)
    group_count = min(5, int(panel.groupby("year", sort=True).size().min()))
    for positions in panel.groupby("year", sort=True).indices.values():
        shuffled = np.asarray(positions, dtype=int).copy()
        rng.shuffle(shuffled)
        for group, rows in enumerate(np.array_split(shuffled, group_count)):
            group_by_row[rows] = group
    folds: list[SplitFold] = []
    years = panel["year"].astype(int).to_numpy()
    for year in sorted(s1_by_year):
        for group in range(group_count):
            test_index = np.flatnonzero((years == year) & (group_by_row == group))
            if len(test_index) == 0:
                continue
            test_set = set(test_index.tolist())
            mandatory = set(np.flatnonzero((years == year) & ~np.isin(np.arange(len(panel)), test_index)).tolist())
            requested_size = min(s1_by_year[year].train_size, len(panel) - len(test_set))
            requested_size = max(requested_size, len(mandatory))
            available = panel.drop(index=list(test_set)).copy()
            other_positions = np.asarray(
                sorted(set(available.index.astype(int).tolist()) - mandatory),
                dtype=int,
            )
            extra_size = requested_size - len(mandatory)
            sampled_relative = _sample_stratified_positions(
                panel.loc[other_positions].reset_index(drop=True),
                extra_size,
                seed + 1000 + (year - int(panel["year"].min())) * group_count + group,
            )
            sampled_original = other_positions[sampled_relative]
            train_index = tuple(sorted(mandatory | set(sampled_original.tolist())))
            folds.append(
                SplitFold(
                    "S0_matched_to_S1",
                    f"S0m_year_{year}_group_{group + 1:02d}",
                    train_index,
                    tuple(test_index.tolist()),
                    {
                        "seed": seed,
                        "held_out_test_year": year,
                        "random_test_group": group + 1,
                        "requested_training_size": requested_size,
                        "actual_training_size": len(train_index),
                        "matching_target": s1_by_year[year].fold_id,
                        "same_year_non_test_rows_forced_into_train": True,
                        "target_transform": "raw_yield",
                    },
                )
            )
    assert_fold_partition(folds, len(panel))
    return folds


def s1_matched_to_s3(panel: pd.DataFrame, seed: int, s3_folds: Sequence[SplitFold]) -> list[SplitFold]:
    folds: list[SplitFold] = []
    for fold_number, s3_fold in enumerate(s3_folds):
        year = int(s3_fold.metadata["held_out_year"])
        block = str(s3_fold.metadata["held_out_spatial_block"])
        candidates = panel[panel["year"] != year].reset_index()
        selected = _sample_stratified_positions(candidates, s3_fold.train_size, seed + 20000 + fold_number)
        train_index = tuple(sorted(candidates.iloc[selected]["index"].astype(int).tolist()))
        folds.append(
            SplitFold(
                "S1_matched_to_S3",
                f"S1m_year_{year}_block_{block}",
                train_index,
                s3_fold.test_index,
                {
                    "seed": seed,
                    "held_out_year": year,
                    "test_spatial_block": block,
                    "requested_training_size": s3_fold.train_size,
                    "actual_training_size": len(train_index),
                    "matching_target": s3_fold.fold_id,
                    "spatial_block_history_allowed": True,
                    "target_transform": "county_linear_anomaly",
                },
            )
        )
    assert_fold_partition(folds, len(panel))
    return folds


def save_folds(folds: Sequence[SplitFold], path: Path) -> None:
    write_json(
        path,
        {"format": "yield-skill-split-v1", "folds": [jsonable(fold.as_dict()) for fold in folds]},
    )


def _baseline_predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "climatology": fit_fold_matched_climatology(train).predict(test),
        "trend_extrapolation": fit_fold_matched_trend_extrapolation(train).predict(test),
        "spatial_nearest_neighbor": fit_fold_matched_spatial_nearest_neighbor(train).predict(test),
    }


def run_scheme(
    panel: pd.DataFrame,
    folds: Sequence[SplitFold],
    *,
    model_name: str,
    scheme: str,
    seed: int,
    features: Sequence[str],
    implementation: Mapping[str, Any],
    detrend: bool,
    output_dir: Path,
    log_path: Path,
    require_full_panel_coverage: bool = True,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    audits: list[dict[str, Any]] = []
    started = time.monotonic()

    def execute_fold(fold: SplitFold) -> tuple[pd.DataFrame, dict[str, Any]]:
        train = panel.iloc[list(fold.train_index)].copy()
        test = panel.iloc[list(fold.test_index)].copy()
        prediction, tuning = tune_and_fit_predict(
            model_name,
            "S0" if scheme == "S0_matched_to_S1" else "S1" if scheme == "S1_matched_to_S3" else scheme,
            seed,
            train,
            test,
            features,
            implementation,
            detrend=detrend,
        )
        baselines = _baseline_predictions(train, test)
        fold_output = test[
            ["row_id", "county_fips", "county_name", "year", "crd_abbr", "yield"]
        ].copy()
        fold_output["model"] = model_name
        fold_output["scheme"] = scheme
        fold_output["seed"] = seed
        fold_output["fold_id"] = fold.fold_id
        fold_output["train_rows"] = len(train)
        fold_output["prediction"] = prediction
        for baseline_name, baseline_prediction in baselines.items():
            fold_output[f"baseline_{baseline_name}"] = baseline_prediction
        return (
            fold_output,
            {
                "fold": fold.as_dict(),
                "tuning": tuning,
                "metrics": oof_metrics(test["yield"], prediction),
                "baseline_metrics": {
                    name: oof_metrics(test["yield"], values) for name, values in baselines.items()
                },
            }
        )

    worker_count = min(int(implementation["execution"]["parallel_outer_folds"]), len(folds))
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="phase1-fold") as executor:
        results = executor.map(execute_fold, folds)
        for number, (fold_output, audit) in enumerate(results, start=1):
            rows.append(fold_output)
            audits.append(audit)
        if number == 1 or number % 10 == 0 or number == len(folds):
            log(
                f"{model_name} {scheme} seed={seed}: fold {number}/{len(folds)} complete; elapsed={time.monotonic() - started:.1f}s",
                log_path,
            )
    predictions = pd.concat(rows, ignore_index=True)
    if predictions["row_id"].duplicated().any():
        raise ValueError(f"{scheme} produced duplicate OOF row identifiers")
    if require_full_panel_coverage and len(predictions) != len(panel):
        raise ValueError(f"{scheme} did not produce exactly one prediction per panel row")
    if not require_full_panel_coverage:
        expected_rows = {panel.iloc[index]["row_id"] for fold in folds for index in fold.test_index}
        if set(predictions["row_id"]) != expected_rows:
            raise ValueError(f"{scheme} prediction rows do not equal its declared outer-test rows")
    model_dir = output_dir / "models" / model_name / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(model_dir / f"oof_{scheme}.csv", index=False)
    write_json(model_dir / f"fold_audit_{scheme}.json", jsonable(audits))
    return predictions


def aggregate_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    overall = oof_metrics(predictions["yield"], predictions["prediction"])
    baseline = {
        column.removeprefix("baseline_"): oof_metrics(predictions["yield"], predictions[column])
        for column in predictions.columns
        if column.startswith("baseline_")
    }
    by_year = {
        str(year): oof_metrics(group["yield"], group["prediction"])
        for year, group in predictions.groupby("year", sort=True)
    }
    by_block = {
        str(block): oof_metrics(group["yield"], group["prediction"])
        for block, group in predictions.groupby("crd_abbr", sort=True)
    }
    return {"overall": overall, "baselines": baseline, "by_year": by_year, "by_spatial_block": by_block}


def paired_county_bootstrap_gap(
    reference: pd.DataFrame,
    comparison: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    columns = ["row_id", "county_fips", "yield", "prediction"]
    merged = reference[columns].merge(
        comparison[columns],
        on=["row_id", "county_fips", "yield"],
        suffixes=("_reference", "_comparison"),
        validate="one_to_one",
    )
    if len(merged) != len(reference) or len(merged) != len(comparison):
        raise ValueError("paired contrast rows are not identical")
    counties = sorted(merged["county_fips"].unique().tolist())
    merged["sse_reference"] = (
        merged["prediction_reference"].to_numpy(dtype=float) - merged["yield"].to_numpy(dtype=float)
    ) ** 2
    merged["sse_comparison"] = (
        merged["prediction_comparison"].to_numpy(dtype=float) - merged["yield"].to_numpy(dtype=float)
    ) ** 2
    cluster = (
        merged.groupby("county_fips", sort=True)
        .agg(n=("row_id", "size"), sse_reference=("sse_reference", "sum"), sse_comparison=("sse_comparison", "sum"))
        .reindex(counties)
    )
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(counties), size=(replicates, len(counties)))
    counts = cluster["n"].to_numpy(dtype=float)[sampled].sum(axis=1)
    reference_mse = cluster["sse_reference"].to_numpy(dtype=float)[sampled].sum(axis=1) / counts
    comparison_mse = cluster["sse_comparison"].to_numpy(dtype=float)[sampled].sum(axis=1) / counts
    gaps = (comparison_mse - reference_mse) / reference_mse
    return {
        "unit": "county",
        "replicates": replicates,
        "lower_95": float(np.quantile(gaps, 0.025)),
        "median": float(np.quantile(gaps, 0.5)),
        "upper_95": float(np.quantile(gaps, 0.975)),
    }


def evaluate_subset(
    subset_name: str,
    panel: pd.DataFrame,
    *,
    protocol: Mapping[str, Any],
    implementation: Mapping[str, Any],
    features: Sequence[str],
    output_dir: Path,
    log_path: Path,
) -> dict[str, Any]:
    subset_dir = output_dir / "subsets" / subset_name
    subset_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(subset_dir / "panel.csv", index=False)
    seeds = [int(value) for value in protocol["seeds"]]
    primary = subset_name == "primary"
    smoke = subset_name == "smoke"
    if smoke:
        schemes_requested = ["S0_matched_to_S1", "S1", "S3", "S1_matched_to_S3"]
    else:
        schemes_requested = (
            implementation["sensitivity_scope"][subset_name]["schemes"]
            if not primary
            else implementation["sensitivity_scope"]["primary"]["schemes"]
        )
    seed_summaries: list[dict[str, Any]] = []
    prediction_cache: dict[tuple[str, int, str], pd.DataFrame] = {}
    if smoke:
        seeds = seeds[:1]
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        s1_folds = s1_leave_one_year_out(panel)
        s3_folds = s3_joint_year_spatial_block(panel)
        folds_by_scheme: dict[str, list[SplitFold]] = {
            "S0": s0_random_crossfit(panel, n_splits=5, seed=seed),
            "S0_matched_to_S1": s0_matched_to_s1(panel, seed, s1_folds),
            "S1": s1_folds,
            "S2": s2_fold_local_detrend(panel),
            "S3": s3_folds,
            "S1_matched_to_S3": s1_matched_to_s3(panel, seed, s3_folds),
        }
        if primary:
            folds_by_scheme["S1b"] = s1b_rolling_origin(
                panel,
                test_years=protocol["schemes"]["S1b_rolling_origin"]["test_years"],
                minimum_training_years=protocol["schemes"]["S1b_rolling_origin"]["minimum_training_years"],
            )
        split_dir = subset_dir / "splits" / f"seed_{seed}"
        for scheme in schemes_requested:
            save_folds(folds_by_scheme[scheme], split_dir / f"{scheme}.json")
        for model_name in protocol["models"]:
            scheme_metrics: dict[str, Any] = {}
            for scheme in schemes_requested:
                detrend = scheme in {"S2", "S3"}
                prediction = run_scheme(
                    panel,
                    folds_by_scheme[scheme],
                    model_name=model_name,
                    scheme=scheme,
                    seed=seed,
                    features=features,
                    implementation=implementation,
                    detrend=detrend,
                    output_dir=subset_dir,
                    log_path=log_path,
                    require_full_panel_coverage=scheme != "S1b",
                )
                prediction_cache[(model_name, seed, scheme)] = prediction
                scheme_metrics[scheme] = aggregate_metrics(prediction)
            s0m = prediction_cache[(model_name, seed, "S0_matched_to_S1")]
            s1 = prediction_cache[(model_name, seed, "S1")]
            s1m = prediction_cache[(model_name, seed, "S1_matched_to_S3")]
            s3 = prediction_cache[(model_name, seed, "S3")]
            g01 = relative_mse_gap(
                scheme_metrics["S0_matched_to_S1"]["overall"]["mse"],
                scheme_metrics["S1"]["overall"]["mse"],
            )
            g13 = relative_mse_gap(
                scheme_metrics["S1_matched_to_S3"]["overall"]["mse"],
                scheme_metrics["S3"]["overall"]["mse"],
            )
            entry: dict[str, Any] = {
                "subset": subset_name,
                "model": model_name,
                "seed": seed,
                "metrics": scheme_metrics,
                "G01": g01,
                "G13": g13,
            }
            if primary:
                replicates = int(protocol["metrics"]["bootstrap_replicates"])
                entry["bootstrap"] = {
                    "G01": paired_county_bootstrap_gap(
                        s0m,
                        s1,
                        replicates=replicates,
                        seed=int(implementation["bootstrap"]["seed_offset"]) + seed,
                    ),
                    "G13": paired_county_bootstrap_gap(
                        s1m,
                        s3,
                        replicates=replicates,
                        seed=int(implementation["bootstrap"]["seed_offset"]) + 1000 + seed,
                    ),
                }
            seed_summaries.append(entry)
            write_json(
                subset_dir / "models" / model_name / f"seed_{seed}" / "summary.json",
                jsonable(entry),
            )
    model_decisions: list[dict[str, Any]] = []
    for model_name in protocol["models"]:
        entries = [entry for entry in seed_summaries if entry["model"] == model_name]
        for gap in ("G01", "G13"):
            values = [float(entry[gap]) for entry in entries]
            positive = sum(value > 0 for value in values)
            mean_gap = float(np.mean(values))
            passes = mean_gap >= float(protocol["decision"]["threshold_relative_mse_gap"]) and positive >= 4
            model_decisions.append(
                {
                    "model": model_name,
                    "gap": gap,
                    "seed_values": values,
                    "mean_relative_mse_gap": mean_gap,
                    "positive_seed_count": positive,
                    "passes_five_percent_rule": mean_gap >= float(protocol["decision"]["threshold_relative_mse_gap"]),
                    "passes_direction_rule": positive >= 4,
                    "go": passes,
                }
            )
    result = {
        "subset": subset_name,
        "row_count": len(panel),
        "county_count": int(panel["county_fips"].nunique()),
        "year_min": int(panel["year"].min()),
        "year_max": int(panel["year"].max()),
        "seed_summaries": seed_summaries,
        "model_gap_decisions": model_decisions,
        "go": any(item["go"] for item in model_decisions),
    }
    write_json(subset_dir / "subset_summary.json", jsonable(result))
    return result


def missingness_direction_status(primary: Mapping[str, Any], sensitivities: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    primary_lookup = {
        (item["model"], item["gap"]): np.sign(item["mean_relative_mse_gap"])
        for item in primary["model_gap_decisions"]
    }
    conflicts: list[dict[str, Any]] = []
    for sensitivity in sensitivities:
        for item in sensitivity["model_gap_decisions"]:
            key = (item["model"], item["gap"])
            direction = np.sign(item["mean_relative_mse_gap"])
            if direction != primary_lookup[key]:
                conflicts.append(
                    {
                        "subset": sensitivity["subset"],
                        "model": item["model"],
                        "gap": item["gap"],
                        "primary_direction": int(primary_lookup[key]),
                        "sensitivity_direction": int(direction),
                    }
                )
    return {
        "status": "MISSINGNESS_SENSITIVE" if conflicts else "DIRECTION_STABLE",
        "direction_conflicts": conflicts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--skip-sensitivities", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    root = args.project_root.resolve()
    protocol_path = root / "configs" / "phase1_kill_test.yaml"
    implementation_path = root / "configs" / "phase1_implementation_freeze_v0.1.yaml"
    protocol = load_yaml(protocol_path)
    implementation = load_yaml(implementation_path)
    if implementation["status"] != "frozen_before_formal_result_computation":
        raise ValueError("implementation freeze is not in the required pre-result state")

    final_dir = root / "results" / "phase1" / f"run_{args.run_id}"
    staging_dir = root / "results" / "phase1" / f".staging_{args.run_id}"
    if final_dir.exists() or staging_dir.exists():
        raise FileExistsError(f"run id already exists: {args.run_id}")
    staging_dir.mkdir(parents=True)
    log_path = staging_dir / "run.log"
    started_at = datetime.now(UTC)
    try:
        log(f"Phase 1 run started: {args.run_id}", log_path)
        panel, manifest = build_phase1_panel(root)
        subsets = panel_subsets(root, panel)
        panel.to_csv(staging_dir / "processed_panel.csv", index=False)
        write_json(staging_dir / "feature_manifest.json", manifest)
        shutil.copy2(protocol_path, staging_dir / protocol_path.name)
        shutil.copy2(implementation_path, staging_dir / implementation_path.name)
        checksums = {
            str(protocol_path.relative_to(root)): sha256_file(protocol_path),
            str(implementation_path.relative_to(root)): sha256_file(implementation_path),
            manifest["yield_raw_file"]: sha256_file(root / manifest["yield_raw_file"]),
        }
        daymet_dir = root / "data" / "raw" / "weather" / "daymet_iowa_counties_v4r1"
        checksums["daymet_county_files_combined"] = hashlib.sha256(
            "".join(
                f"{path.name}:{sha256_file(path)}\n" for path in sorted(daymet_dir.glob("county_*.json"))
            ).encode()
        ).hexdigest().upper()
        write_json(staging_dir / "source_checksums.json", checksums)
        write_json(
            staging_dir / "environment.json",
            {
                "started_at": started_at.isoformat(),
                "python": sys.version,
                "executable": sys.executable,
                "platform": platform.platform(),
                "packages": {
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit_learn": sklearn.__version__,
                    "xgboost": xgboost.__version__,
                    "pyyaml": yaml.__version__,
                },
                "cpu_count": os.cpu_count(),
            },
        )
        log(f"panel ready: rows={len(panel)}, features={manifest['feature_count']}", log_path)
        primary_name = "smoke" if args.smoke else "primary"
        primary_panel = subsets["balanced_prefix_all_counties"] if args.smoke else subsets["primary"]
        primary = evaluate_subset(
            primary_name,
            primary_panel,
            protocol=protocol,
            implementation=implementation,
            features=feature_columns(manifest),
            output_dir=staging_dir,
            log_path=log_path,
        )
        sensitivities: list[dict[str, Any]] = []
        if not args.skip_sensitivities and not args.smoke:
            for name in ("complete_counties_all_years", "balanced_prefix_all_counties"):
                sensitivities.append(
                    evaluate_subset(
                        name,
                        subsets[name],
                        protocol=protocol,
                        implementation=implementation,
                        features=feature_columns(manifest),
                        output_dir=staging_dir,
                        log_path=log_path,
                    )
                )
        missingness = (
            missingness_direction_status(primary, sensitivities)
            if sensitivities
            else {"status": "NOT_RUN", "direction_conflicts": []}
        )
        completed_at = datetime.now(UTC)
        decision = {
            "run_id": args.run_id,
            "status": "COMPLETED",
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "elapsed_seconds": (completed_at - started_at).total_seconds(),
            "primary_go": primary["go"],
            "decision": (
                "SMOKE_ONLY_NO_DECISION"
                if args.smoke
                else "GO"
                if primary["go"]
                else "FAIL_ADD_SECOND_STATE_RETEST"
            ),
            "primary_model_gap_decisions": primary["model_gap_decisions"],
            "missingness_sensitivity": missingness,
            "weather_representation_gate": "PRELIMINARY_REPRESENTATIVE_POINT_MULTI_POINT_SENSITIVITY_NOT_YET_RUN",
            "interpretation_status": (
                "MISSINGNESS_SENSITIVE_PRELIMINARY"
                if missingness["status"] == "MISSINGNESS_SENSITIVE"
                else "PRELIMINARY_PENDING_MULTI_POINT_WEATHER_SENSITIVITY"
            ),
        }
        write_json(staging_dir / "decision.json", jsonable(decision))
        write_json(
            staging_dir / "run_manifest.json",
            {
                "run_id": args.run_id,
                "files": sorted(
                    str(path.relative_to(staging_dir)) for path in staging_dir.rglob("*") if path.is_file()
                ),
                "credential_values_recorded": False,
                "raw_targets_imputed": False,
            "formal_result_scope": (
                "SMOKE TEST ONLY - NOT A FORMAL KILL TEST RESULT"
                if args.smoke
                else "Iowa corn preliminary representative-point Kill Test"
            ),
            },
        )
        log(f"Phase 1 run completed: decision={decision['decision']}", log_path)
        atomic_replace_directory(staging_dir, final_dir)
        print(final_dir)
    except Exception as exc:
        write_json(
            staging_dir / "failure.json",
            {
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "failed_at": datetime.now(UTC).isoformat(),
            },
        )
        log(f"Phase 1 run failed: {type(exc).__name__}: {exc}", log_path)
        raise


if __name__ == "__main__":
    main()
