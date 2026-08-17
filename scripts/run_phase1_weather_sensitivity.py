"""Build, run, and audit the frozen five-point Phase 1 weather sensitivity gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_iowa_daymet_coverage import (
    build_daymet_url,
    immutable_write_bytes,
    validate_daymet_payload,
)
from src.blocking import SplitFold, assert_fold_partition
from src.features.weather_sensitivity import (
    POINT_ORDER,
    aggregate_mean_weather,
    build_county_five_point_rows,
    haversine_km,
    load_iowa_county_geometries,
)
from src.models.metrics import oof_metrics, weather_skill
from src.models.phase1 import tune_and_fit_predict

REFERENCE_RUN = PROJECT_ROOT / "results" / "phase1" / "run_iowa_corn_formal_20260812"
MULTIPOINT_DIR = PROJECT_ROOT / "data" / "raw" / "weather" / "daymet_iowa_counties_multipoint_v4r1"
CENTER_DIR = PROJECT_ROOT / "data" / "raw" / "weather" / "daymet_iowa_counties_v4r1"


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


def log(message: str, path: Path) -> None:
    rendered = f"[{datetime.now(UTC).isoformat()}] {message}"
    print(rendered, flush=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(rendered + "\n")


def load_center_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 99:
        raise ValueError(f"expected 99 center points, found {len(rows)}")
    return rows


def write_points_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["county_fips", "county_name", "point_id", "latitude", "longitude"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})


def prepare_points(config: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    geometry_path = PROJECT_ROOT / config["county_geometry"]["local_path"]
    center_path = PROJECT_ROOT / "configs" / "iowa_county_daymet_points_v2024.csv"
    geometries = load_iowa_county_geometries(geometry_path)
    points = build_county_five_point_rows(
        load_center_rows(center_path),
        geometries,
        boundary_fraction=float(config["point_generation"]["boundary_fraction"]),
    )
    point_path = PROJECT_ROOT / "configs" / "iowa_county_daymet_multipoints_v0.1.csv"
    write_points_csv(point_path, points)
    distances: list[float] = []
    by_county: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for point in points:
        by_county[str(point["county_fips"])].append(point)
    for county_points in by_county.values():
        center = next(item for item in county_points if item["point_id"] == "center")
        for point in county_points:
            if point["point_id"] == "center":
                continue
            distances.append(
                haversine_km(
                    float(center["latitude"]),
                    float(center["longitude"]),
                    float(point["latitude"]),
                    float(point["longitude"]),
                )
            )
    audit = {
        "status": "PASS",
        "point_count": len(points),
        "county_count": len(by_county),
        "points_per_county": sorted({len(value) for value in by_county.values()}),
        "directions": list(POINT_ORDER),
        "offset_distance_km": {
            "minimum": float(np.min(distances)),
            "mean": float(np.mean(distances)),
            "maximum": float(np.max(distances)),
        },
        "geometry_sha256": sha256_file(geometry_path),
        "points_csv": str(point_path.relative_to(PROJECT_ROOT)),
        "points_csv_sha256": sha256_file(point_path),
    }
    return points, audit


def point_target(county_fips: str, point_id: str) -> Path:
    if point_id == "center":
        return CENTER_DIR / f"county_{county_fips}.json"
    return MULTIPOINT_DIR / f"county_{county_fips}_{point_id}.json"


def validate_local_point(point: Mapping[str, Any], start_year: int, end_year: int) -> dict[str, Any]:
    target = point_target(str(point["county_fips"]), str(point["point_id"]))
    payload = json.loads(target.read_text(encoding="utf-8"))
    validation = validate_daymet_payload(
        payload,
        latitude=float(point["latitude"]),
        longitude=float(point["longitude"]),
        start_year=start_year,
        end_year=end_year,
    )
    return {
        "county_fips": str(point["county_fips"]),
        "point_id": str(point["point_id"]),
        "path": str(target.relative_to(PROJECT_ROOT)),
        "status": "PASS_REUSED",
        "size_bytes": target.stat().st_size,
        "sha256": sha256_file(target),
        "validation": validation,
    }


def build_curl_command(url: str, output_path: Path, timeout: float) -> list[str]:
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("system curl is required for the frozen Daymet transport")
    return [
        curl,
        "--tlsv1.2",
        "--http1.1",
        "--compressed",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        "3",
        "--retry-all-errors",
        "--connect-timeout",
        "30",
        "--max-time",
        str(max(1, int(timeout))),
        "--output",
        str(output_path),
        url,
    ]


def fetch_daymet_with_curl(url: str, target: Path, timeout: float) -> tuple[bytes, dict[str, Any]]:
    temporary = target.with_name(target.name + ".download")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.unlink(missing_ok=True)
    try:
        completed = subprocess.run(
            build_curl_command(url, temporary, timeout),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout + 90,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip()[-1000:]
            raise RuntimeError(f"curl exited {completed.returncode}: {detail}")
        raw = temporary.read_bytes()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("curl Daymet response is not UTF-8 JSON") from exc
        if not isinstance(payload, dict):
            raise TypeError("curl Daymet response must be a JSON object")
        return raw, payload
    finally:
        temporary.unlink(missing_ok=True)


def fetch_one_point(
    point: Mapping[str, Any],
    *,
    start_year: int,
    end_year: int,
    timeout: float,
) -> dict[str, Any]:
    target = point_target(str(point["county_fips"]), str(point["point_id"]))
    if target.exists():
        return validate_local_point(point, start_year, end_year)
    url = build_daymet_url(
        float(point["latitude"]), float(point["longitude"]), start_year, end_year
    )
    raw, payload = fetch_daymet_with_curl(url, target, timeout)
    validation = validate_daymet_payload(
        payload,
        latitude=float(point["latitude"]),
        longitude=float(point["longitude"]),
        start_year=start_year,
        end_year=end_year,
    )
    reused = immutable_write_bytes(target, raw)
    return {
        "county_fips": str(point["county_fips"]),
        "point_id": str(point["point_id"]),
        "path": str(target.relative_to(PROJECT_ROOT)),
        "url": url,
        "status": "PASS_REUSED" if reused else "PASS",
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest().upper(),
        "validation": validation,
    }


def download_points(
    points: Sequence[Mapping[str, Any]],
    *,
    start_year: int,
    end_year: int,
    timeout: float,
    workers: int,
    log_path: Path,
) -> dict[str, Any]:
    MULTIPOINT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="daymet-point") as executor:
        future_map = {
            executor.submit(
                fetch_one_point,
                point,
                start_year=start_year,
                end_year=end_year,
                timeout=timeout,
            ): point
            for point in points
        }
        for completed, future in enumerate(as_completed(future_map), start=1):
            point = future_map[future]
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001 - preserve all successes for resume
                failures.append(
                    {
                        "county_fips": str(point["county_fips"]),
                        "point_id": str(point["point_id"]),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            if completed == 1 or completed % 20 == 0 or completed == len(points):
                log(
                    f"Daymet points {completed}/{len(points)} complete; failures={len(failures)}; "
                    f"elapsed={time.monotonic() - started:.1f}s",
                    log_path,
                )
    results.sort(key=lambda item: (item["county_fips"], POINT_ORDER.index(item["point_id"])))
    failures.sort(key=lambda item: (item["county_fips"], item["point_id"]))
    report = {
        "status": "PASS" if not failures and len(results) == len(points) else "FAILED",
        "requested_point_count": len(points),
        "passed_point_count": len(results),
        "failed_point_count": len(failures),
        "results": results,
        "failures": failures,
    }
    if failures:
        raise RuntimeError(f"Daymet multi-point download has {len(failures)} failed points")
    return report


def point_paths_for_county(county_fips: str) -> list[Path]:
    paths = [point_target(county_fips, point_id) for point_id in POINT_ORDER]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing Daymet point files for {county_fips}: {missing}")
    return paths


def build_multi_point_panel(implementation: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    reference = pd.read_csv(
        REFERENCE_RUN / "processed_panel.csv", dtype={"county_fips": str, "row_id": str}
    )
    reference["county_fips"] = reference["county_fips"].str.zfill(5)
    weather_rows: list[dict[str, Any]] = []
    for county_fips in sorted(reference["county_fips"].unique()):
        weather_rows.extend(
            aggregate_mean_weather(
                point_paths_for_county(county_fips), county_fips, implementation
            )
        )
    weather = pd.DataFrame(weather_rows)
    if len(weather) != 2475 or weather.duplicated(["county_fips", "year"]).any():
        raise ValueError("multi-point weather must contain 2,475 unique county-years")
    weather_features = [column for column in weather.columns if column not in {"county_fips", "year"}]
    non_weather = [column for column in reference.columns if column not in weather_features]
    panel = reference[non_weather].merge(
        weather, on=["county_fips", "year"], how="left", validate="one_to_one"
    )
    panel = panel[reference.columns]
    if panel["row_id"].tolist() != reference["row_id"].tolist():
        raise ValueError("multi-point panel does not preserve reference row order")
    if panel.isna().any().any():
        raise ValueError("multi-point panel contains missing values")
    manifest = {
        "row_count": len(panel),
        "county_count": int(panel["county_fips"].nunique()),
        "weather_feature_count": len(weather_features),
        "weather_features": weather_features,
        "aggregation": "daily_arithmetic_mean_across_five_points_before_feature_engineering",
        "reference_row_order_sha256": hashlib.sha256(
            "\n".join(panel["row_id"].astype(str)).encode()
        ).hexdigest().upper(),
    }
    return panel, manifest


def load_folds(path: Path) -> list[SplitFold]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    folds = [
        SplitFold(
            str(item["scheme"]),
            str(item["fold_id"]),
            tuple(item["train_index"]),
            tuple(item["test_index"]),
            dict(item["metadata"]),
        )
        for item in payload["folds"]
    ]
    return folds


def reference_oof(model: str, seed: int) -> pd.DataFrame:
    return pd.read_csv(
        REFERENCE_RUN
        / "subsets"
        / "primary"
        / "models"
        / model
        / f"seed_{seed}"
        / "oof_S3.csv",
        dtype={"county_fips": str, "row_id": str},
    )


def run_model_seed(
    panel: pd.DataFrame,
    folds: Sequence[SplitFold],
    *,
    model: str,
    seed: int,
    features: Sequence[str],
    implementation: Mapping[str, Any],
    output_dir: Path,
    log_path: Path,
) -> dict[str, Any]:
    rows: list[pd.DataFrame] = []
    audits: list[dict[str, Any]] = []
    started = time.monotonic()

    def execute(fold: SplitFold) -> tuple[pd.DataFrame, dict[str, Any]]:
        train = panel.iloc[list(fold.train_index)].copy()
        test = panel.iloc[list(fold.test_index)].copy()
        prediction, tuning = tune_and_fit_predict(
            model,
            "S3",
            seed,
            train,
            test,
            features,
            implementation,
            detrend=True,
        )
        output = test[["row_id", "county_fips", "county_name", "year", "crd_abbr", "yield"]].copy()
        output["model"] = model
        output["scheme"] = "S3_multi_point"
        output["seed"] = seed
        output["fold_id"] = fold.fold_id
        output["train_rows"] = len(train)
        output["prediction"] = prediction
        return output, {"fold": fold.as_dict(), "tuning": tuning}

    workers = min(int(implementation["execution"]["parallel_outer_folds"]), len(folds))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="weather-s3") as executor:
        for number, (fold_output, audit) in enumerate(executor.map(execute, folds), start=1):
            rows.append(fold_output)
            audits.append(audit)
            if number == 1 or number % 25 == 0 or number == len(folds):
                log(
                    f"{model} S3 multi-point seed={seed}: fold {number}/{len(folds)}; "
                    f"elapsed={time.monotonic() - started:.1f}s",
                    log_path,
                )
    oof = pd.concat(rows, ignore_index=True)
    if len(oof) != len(panel) or oof["row_id"].duplicated().any():
        raise ValueError("multi-point S3 did not produce one OOF row per panel row")
    reference = reference_oof(model, seed)
    baseline = reference[["row_id", "baseline_climatology"]]
    oof = oof.merge(baseline, on="row_id", how="left", validate="one_to_one")
    if oof["baseline_climatology"].isna().any():
        raise ValueError("reference climatology baseline did not cover multi-point OOF rows")
    model_dir = output_dir / "models" / model / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    oof.to_csv(model_dir / "oof_S3_multi_point.csv", index=False)
    write_json(model_dir / "fold_audit_S3_multi_point.json", audits)
    model_metrics = oof_metrics(oof["yield"], oof["prediction"])
    climatology_metrics = oof_metrics(oof["yield"], oof["baseline_climatology"])
    skill = weather_skill(float(model_metrics["mse"]), float(climatology_metrics["mse"]))
    reference_metrics = oof_metrics(reference["yield"], reference["prediction"])
    reference_climatology = oof_metrics(reference["yield"], reference["baseline_climatology"])
    representative_skill = weather_skill(
        float(reference_metrics["mse"]), float(reference_climatology["mse"])
    )
    result = {
        "model": model,
        "seed": seed,
        "representative_point": {
            "model_metrics": reference_metrics,
            "climatology_metrics": reference_climatology,
            "weather_skill": representative_skill,
        },
        "multi_point_mean": {
            "model_metrics": model_metrics,
            "climatology_metrics": climatology_metrics,
            "weather_skill": skill,
        },
        "skill_difference": skill - representative_skill,
        "relative_skill_difference": abs(skill - representative_skill) / abs(representative_skill),
        "direction_agreement": bool(np.sign(skill) == np.sign(representative_skill)),
    }
    write_json(model_dir / "summary.json", result)
    return result


def gate_decision(results: Sequence[Mapping[str, Any]], tolerance: float) -> dict[str, Any]:
    by_model: list[dict[str, Any]] = []
    for model in sorted({str(result["model"]) for result in results}):
        entries = [result for result in results if result["model"] == model]
        representative = [float(result["representative_point"]["weather_skill"]) for result in entries]
        multi_point = [float(result["multi_point_mean"]["weather_skill"]) for result in entries]
        relative = [float(result["relative_skill_difference"]) for result in entries]
        direction = [bool(result["direction_agreement"]) for result in entries]
        mean_representative = float(np.mean(representative))
        mean_multi_point = float(np.mean(multi_point))
        mean_relative_difference = abs(mean_multi_point - mean_representative) / abs(mean_representative)
        passes_direction = bool(np.sign(mean_multi_point) == np.sign(mean_representative)) and all(direction)
        passes_tolerance = mean_relative_difference <= tolerance and max(relative) <= tolerance
        by_model.append(
            {
                "model": model,
                "representative_seed_skills": representative,
                "multi_point_seed_skills": multi_point,
                "relative_seed_differences": relative,
                "mean_representative_skill": mean_representative,
                "mean_multi_point_skill": mean_multi_point,
                "relative_mean_skill_difference": mean_relative_difference,
                "direction_agreement_all_seeds": passes_direction,
                "within_tolerance_mean_and_all_seeds": passes_tolerance,
                "passes": passes_direction and passes_tolerance,
            }
        )
    passed = all(item["passes"] for item in by_model)
    return {
        "status": "PASS" if passed else "WEATHER_SKILL_REPRESENTATION_SENSITIVE",
        "weather_skill_interpretation_gate_passed": passed,
        "relative_skill_difference_tolerance": tolerance,
        "models": by_model,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="iowa_corn_weather_multipoint_20260812")
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--download-timeout", type=float, default=180.0)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--points-only", action="store_true")
    args = parser.parse_args()

    sensitivity_path = PROJECT_ROOT / "configs" / "phase1_weather_sensitivity_implementation_v0.1.yaml"
    implementation_path = PROJECT_ROOT / "configs" / "phase1_implementation_freeze_v0.1.yaml"
    policy_path = PROJECT_ROOT / "configs" / "weather_aggregation_policy_v0.1.yaml"
    sensitivity = load_yaml(sensitivity_path)
    implementation = load_yaml(implementation_path)
    policy = load_yaml(policy_path)
    if sensitivity["status"] != "frozen_before_multi_point_daymet_download":
        raise ValueError("weather sensitivity implementation is not frozen before download")
    if args.download_workers < 1:
        raise ValueError("download-workers must be positive")

    final_dir = PROJECT_ROOT / "results" / "phase1" / f"run_{args.run_id}"
    staging_dir = PROJECT_ROOT / "results" / "phase1" / f".staging_{args.run_id}"
    if final_dir.exists():
        raise FileExistsError(f"run id already exists: {args.run_id}")
    if staging_dir.exists():
        raise FileExistsError(
            f"staging run id already exists; preserve it as a failed audit before retrying: {args.run_id}"
        )
    staging_dir.mkdir(parents=True)
    log_path = staging_dir / "run.log"
    started_at = datetime.now(UTC)
    try:
        log(f"Phase 1 weather sensitivity started: {args.run_id}", log_path)
        points, point_audit = prepare_points(sensitivity)
        write_json(staging_dir / "point_generation_audit.json", point_audit)
        shutil.copy2(sensitivity_path, staging_dir / sensitivity_path.name)
        shutil.copy2(policy_path, staging_dir / policy_path.name)
        if args.points_only:
            log("point-only validation completed", log_path)
            staging_dir.replace(final_dir)
            print(final_dir)
            return
        if args.skip_download:
            download_report = {
                "status": "PASS_REUSED",
                "results": [
                    validate_local_point(
                        point,
                        int(sensitivity["daymet"]["years"][0]),
                        int(sensitivity["daymet"]["years"][1]),
                    )
                    for point in points
                ],
                "failures": [],
            }
        else:
            all_results: dict[tuple[str, str], dict[str, Any]] = {}
            pending: list[Mapping[str, Any]] = list(points)
            round_failures: list[dict[str, Any]] = []
            for attempt in range(1, 4):
                try:
                    report = download_points(
                        pending,
                        start_year=int(sensitivity["daymet"]["years"][0]),
                        end_year=int(sensitivity["daymet"]["years"][1]),
                        timeout=args.download_timeout,
                        workers=args.download_workers,
                        log_path=log_path,
                    )
                    for item in report["results"]:
                        all_results[(item["county_fips"], item["point_id"])] = item
                    pending = []
                    round_failures = []
                    break
                except RuntimeError:
                    # Successful immutable files are retained. Reconstruct the pending
                    # set from disk and retry only genuinely absent points.
                    next_pending = [
                        point
                        for point in pending
                        if not point_target(
                            str(point["county_fips"]), str(point["point_id"])
                        ).exists()
                    ]
                    completed = [point for point in pending if point not in next_pending]
                    for point in completed:
                        item = validate_local_point(
                            point,
                            int(sensitivity["daymet"]["years"][0]),
                            int(sensitivity["daymet"]["years"][1]),
                        )
                        all_results[(item["county_fips"], item["point_id"])] = item
                    round_failures = [
                        {
                            "county_fips": str(point["county_fips"]),
                            "point_id": str(point["point_id"]),
                        }
                        for point in next_pending
                    ]
                    pending = next_pending
                    log(
                        f"Daymet retry audit: attempt={attempt}, pending={len(pending)}",
                        log_path,
                    )
                    if not pending:
                        break
            if pending:
                raise RuntimeError(
                    f"Daymet multi-point download still has {len(pending)} missing points after 3 attempts"
                )
            ordered_results = sorted(
                all_results.values(),
                key=lambda item: (item["county_fips"], POINT_ORDER.index(item["point_id"])),
            )
            download_report = {
                "status": "PASS",
                "requested_point_count": len(points),
                "passed_point_count": len(ordered_results),
                "failed_point_count": 0,
                "results": ordered_results,
                "failures": round_failures,
            }
        write_json(staging_dir / "daymet_download_report.json", download_report)
        panel, manifest = build_multi_point_panel(implementation)
        panel.to_csv(staging_dir / "processed_panel_multi_point.csv", index=False)
        write_json(staging_dir / "feature_manifest.json", manifest)
        reference_manifest = json.loads((REFERENCE_RUN / "feature_manifest.json").read_text(encoding="utf-8"))
        features = [str(value) for value in reference_manifest["feature_columns"]]
        results: list[dict[str, Any]] = []
        for model in sensitivity["evaluation"]["models"]:
            for seed_value in sensitivity["evaluation"]["seeds"]:
                seed = int(seed_value)
                split_path = (
                    REFERENCE_RUN
                    / "subsets"
                    / "primary"
                    / "splits"
                    / f"seed_{seed}"
                    / "S3.json"
                )
                folds = load_folds(split_path)
                assert_fold_partition(folds, len(panel))
                results.append(
                    run_model_seed(
                        panel,
                        folds,
                        model=str(model),
                        seed=seed,
                        features=features,
                        implementation=implementation,
                        output_dir=staging_dir,
                        log_path=log_path,
                    )
                )
        tolerance = float(
            policy["phase1_kill_test"]["weather_skill_interpretation_gate"]
            ["relative_mse_skill_difference_tolerance"]
        )
        gate = gate_decision(results, tolerance)
        completed_at = datetime.now(UTC)
        decision = {
            "run_id": args.run_id,
            "status": "COMPLETED",
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "elapsed_seconds": (completed_at - started_at).total_seconds(),
            "reference_run": str(REFERENCE_RUN.relative_to(PROJECT_ROOT)),
            "point_generation": point_audit,
            "gate": gate,
            "interpretation_status": (
                "WEATHER_SKILL_DIRECTIONALLY_STABLE_WITHIN_TOLERANCE"
                if gate["weather_skill_interpretation_gate_passed"]
                else "WEATHER_SKILL_REPRESENTATION_SENSITIVE"
            ),
            "phase1_kill_test_decision_remains": "GO",
        }
        write_json(staging_dir / "decision.json", decision)
        write_json(
            staging_dir / "environment.json",
            {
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
        write_json(
            staging_dir / "source_checksums.json",
            {
                str(sensitivity_path.relative_to(PROJECT_ROOT)): sha256_file(sensitivity_path),
                str(policy_path.relative_to(PROJECT_ROOT)): sha256_file(policy_path),
                sensitivity["county_geometry"]["local_path"]: sha256_file(
                    PROJECT_ROOT / sensitivity["county_geometry"]["local_path"]
                ),
                "multi_point_daymet_combined": hashlib.sha256(
                    "".join(
                        f"{path.name}:{sha256_file(path)}\n"
                        for path in sorted(MULTIPOINT_DIR.glob("county_*.json"))
                    ).encode()
                ).hexdigest().upper(),
            },
        )
        write_json(
            staging_dir / "run_manifest.json",
            {
                "run_id": args.run_id,
                "files": sorted(
                    str(path.relative_to(staging_dir))
                    for path in staging_dir.rglob("*")
                    if path.is_file()
                ),
                "credential_values_recorded": False,
                "raw_targets_imputed": False,
                "formal_result_scope": "Frozen Phase 1 five-point weather representation sensitivity",
            },
        )
        log(f"weather sensitivity completed: {gate['status']}", log_path)
        staging_dir.replace(final_dir)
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
        log(f"weather sensitivity failed: {type(exc).__name__}: {exc}", log_path)
        raise


if __name__ == "__main__":
    main()
