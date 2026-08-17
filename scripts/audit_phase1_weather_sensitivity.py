"""Independently recompute the frozen Phase 1 weather-representation gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_iowa_daymet_coverage import validate_daymet_payload
from src.blocking import SplitFold, assert_fold_partition
from src.features.weather_sensitivity import (
    build_county_five_point_rows,
    load_iowa_county_geometries,
    point_in_geometry,
)

REFERENCE_RUN = PROJECT_ROOT / "results" / "phase1" / "run_iowa_corn_formal_20260812"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def mse(truth: pd.Series, prediction: pd.Series) -> float:
    return float(np.mean((prediction.to_numpy(dtype=float) - truth.to_numpy(dtype=float)) ** 2))


def skill(frame: pd.DataFrame) -> float:
    baseline_mse = mse(frame["yield"], frame["baseline_climatology"])
    return float(1 - mse(frame["yield"], frame["prediction"]) / baseline_mse)


def load_folds(path: Path) -> list[SplitFold]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        SplitFold(
            str(item["scheme"]),
            str(item["fold_id"]),
            tuple(item["train_index"]),
            tuple(item["test_index"]),
            dict(item["metadata"]),
        )
        for item in payload["folds"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "phase1" / "run_iowa_corn_weather_multipoint_20260812",
    )
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    decision = json.loads((run_dir / "decision.json").read_text(encoding="utf-8"))
    config = yaml.safe_load(
        (run_dir / "phase1_weather_sensitivity_implementation_v0.1.yaml").read_text(
            encoding="utf-8"
        )
    )
    errors: list[str] = []
    checks: dict[str, Any] = {}

    geometry_path = PROJECT_ROOT / config["county_geometry"]["local_path"]
    geometries = load_iowa_county_geometries(geometry_path)
    centers = pd.read_csv(
        PROJECT_ROOT / "configs" / "iowa_county_daymet_points_v2024.csv",
        dtype={"county_fips": str},
    ).to_dict("records")
    expected_points = build_county_five_point_rows(
        centers,
        geometries,
        boundary_fraction=float(config["point_generation"]["boundary_fraction"]),
    )
    saved_points = pd.read_csv(
        PROJECT_ROOT / "configs" / "iowa_county_daymet_multipoints_v0.1.csv",
        dtype={"county_fips": str},
    ).sort_values(["county_fips", "point_id"])
    expected_frame = pd.DataFrame(expected_points).sort_values(["county_fips", "point_id"])
    points_equal = (
        saved_points[["county_fips", "county_name", "point_id"]].reset_index(drop=True).equals(
            expected_frame[["county_fips", "county_name", "point_id"]].reset_index(drop=True)
        )
        and np.allclose(saved_points["latitude"], expected_frame["latitude"], atol=1e-12)
        and np.allclose(saved_points["longitude"], expected_frame["longitude"], atol=1e-12)
    )
    if not points_equal:
        errors.append("saved five-point coordinates do not reproduce from frozen geometry rule")
    inside_count = sum(
        point_in_geometry(
            float(row.longitude), float(row.latitude), geometries[str(row.county_fips)]
        )
        for row in saved_points.itertuples(index=False)
    )
    if inside_count != 495:
        errors.append(f"only {inside_count}/495 saved points are inside their county geometry")
    checks["point_generation"] = {
        "reproduces_exactly": points_equal,
        "inside_count": inside_count,
        "geometry_sha256": sha256_file(geometry_path),
        "points_sha256": sha256_file(
            PROJECT_ROOT / "configs" / "iowa_county_daymet_multipoints_v0.1.csv"
        ),
    }

    download = json.loads((run_dir / "daymet_download_report.json").read_text(encoding="utf-8"))
    download_lookup = {
        (str(item["county_fips"]), str(item["point_id"])): item for item in download["results"]
    }
    daymet_errors: list[str] = []
    combined_lines: list[str] = []
    for row in saved_points.itertuples(index=False):
        key = (str(row.county_fips), str(row.point_id))
        item = download_lookup.get(key)
        if item is None:
            daymet_errors.append(f"missing download report row: {key}")
            continue
        path = PROJECT_ROOT / item["path"]
        actual_hash = sha256_file(path)
        if actual_hash != item["sha256"]:
            daymet_errors.append(f"checksum mismatch: {key}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        try:
            validation = validate_daymet_payload(
                payload,
                latitude=float(row.latitude),
                longitude=float(row.longitude),
                start_year=2000,
                end_year=2024,
            )
        except Exception as exc:  # noqa: BLE001 - retain every independent validation error
            daymet_errors.append(f"Daymet validation failed {key}: {type(exc).__name__}: {exc}")
            continue
        if validation["row_count"] != 9125 or any(validation["missing_value_counts"].values()):
            daymet_errors.append(f"Daymet coverage or missingness failed: {key}")
        if row.point_id != "center":
            combined_lines.append(f"{path.name}:{actual_hash}\n")
    if len(download_lookup) != 495:
        daymet_errors.append(f"download report has {len(download_lookup)} unique points, expected 495")
    if daymet_errors:
        errors.extend(daymet_errors)
    combined_hash = hashlib.sha256("".join(sorted(combined_lines)).encode()).hexdigest().upper()
    source_checksums = json.loads((run_dir / "source_checksums.json").read_text(encoding="utf-8"))
    if combined_hash != source_checksums["multi_point_daymet_combined"]:
        errors.append("combined multi-point Daymet checksum does not match source_checksums.json")
    checks["daymet"] = {
        "validated_point_count": 495 - len(daymet_errors),
        "reported_point_count": len(download_lookup),
        "errors": daymet_errors,
        "combined_offset_hash": combined_hash,
    }

    reference_panel = pd.read_csv(
        REFERENCE_RUN / "processed_panel.csv", dtype={"county_fips": str, "row_id": str}
    )
    multi_panel = pd.read_csv(
        run_dir / "processed_panel_multi_point.csv", dtype={"county_fips": str, "row_id": str}
    )
    panel_identity = (
        reference_panel["row_id"].tolist() == multi_panel["row_id"].tolist()
        and reference_panel["yield"].equals(multi_panel["yield"])
        and len(multi_panel) == 2391
        and multi_panel["row_id"].is_unique
        and not multi_panel.isna().any().any()
    )
    if not panel_identity:
        errors.append("multi-point panel does not preserve the 2,391 reference rows and targets")
    checks["panel"] = {"identity_pass": panel_identity, "row_count": len(multi_panel)}

    recomputed: list[dict[str, Any]] = []
    tolerance = float(decision["gate"]["relative_skill_difference_tolerance"])
    for model_entry in decision["gate"]["models"]:
        model = str(model_entry["model"])
        for index, seed in enumerate(config["evaluation"]["seeds"]):
            seed = int(seed)
            reference_path = (
                REFERENCE_RUN
                / "subsets"
                / "primary"
                / "models"
                / model
                / f"seed_{seed}"
                / "oof_S3.csv"
            )
            multi_path = run_dir / "models" / model / f"seed_{seed}" / "oof_S3_multi_point.csv"
            reference = pd.read_csv(reference_path, dtype={"county_fips": str, "row_id": str})
            multi = pd.read_csv(multi_path, dtype={"county_fips": str, "row_id": str})
            if len(reference) != 2391 or len(multi) != 2391:
                errors.append(f"OOF row count mismatch: {model} seed {seed}")
            if reference["row_id"].duplicated().any() or multi["row_id"].duplicated().any():
                errors.append(f"duplicate OOF row: {model} seed {seed}")
            paired = reference[
                ["row_id", "yield", "fold_id", "train_rows", "baseline_climatology", "prediction"]
            ].merge(
                multi[
                    ["row_id", "yield", "fold_id", "train_rows", "baseline_climatology", "prediction"]
                ],
                on="row_id",
                suffixes=("_representative", "_multi"),
                validate="one_to_one",
            )
            if len(paired) != 2391:
                errors.append(f"representative/multi OOF rows are not identical: {model} seed {seed}")
            for column in ("yield", "fold_id", "train_rows", "baseline_climatology"):
                left = paired[f"{column}_representative"]
                right = paired[f"{column}_multi"]
                equal = left.equals(right) if column == "fold_id" else np.allclose(left, right, atol=0, rtol=0)
                if not equal:
                    errors.append(f"OOF {column} mismatch: {model} seed {seed}")
            folds = load_folds(
                REFERENCE_RUN
                / "subsets"
                / "primary"
                / "splits"
                / f"seed_{seed}"
                / "S3.json"
            )
            assert_fold_partition(folds, len(multi_panel))
            declared = {
                multi_panel.iloc[position]["row_id"]: fold.fold_id
                for fold in folds
                for position in fold.test_index
            }
            if any(declared[row.row_id] != row.fold_id for row in multi.itertuples(index=False)):
                errors.append(f"multi-point OOF fold ids differ from frozen splits: {model} seed {seed}")
            representative_skill = skill(reference)
            multi_skill = skill(multi)
            relative = abs(multi_skill - representative_skill) / abs(representative_skill)
            summary = json.loads(
                (run_dir / "models" / model / f"seed_{seed}" / "summary.json").read_text(
                    encoding="utf-8"
                )
            )
            expected_values = [
                float(model_entry["representative_seed_skills"][index]),
                float(model_entry["multi_point_seed_skills"][index]),
                float(model_entry["relative_seed_differences"][index]),
                float(summary["representative_point"]["weather_skill"]),
                float(summary["multi_point_mean"]["weather_skill"]),
                float(summary["relative_skill_difference"]),
            ]
            actual_values = [
                representative_skill,
                multi_skill,
                relative,
                representative_skill,
                multi_skill,
                relative,
            ]
            if not np.allclose(actual_values, expected_values, atol=1e-12, rtol=0):
                errors.append(f"skill recomputation mismatch: {model} seed {seed}")
            recomputed.append(
                {
                    "model": model,
                    "seed": seed,
                    "representative_skill": representative_skill,
                    "multi_point_skill": multi_skill,
                    "relative_difference": relative,
                    "direction_agreement": bool(
                        np.sign(representative_skill) == np.sign(multi_skill)
                    ),
                    "within_tolerance": relative <= tolerance,
                }
            )
    recomputed_pass = all(
        item["direction_agreement"] and item["within_tolerance"] for item in recomputed
    )
    if recomputed_pass != bool(decision["gate"]["weather_skill_interpretation_gate_passed"]):
        errors.append("recomputed mechanical gate differs from decision.json")
    checks["oof_and_gate"] = {
        "comparisons": recomputed,
        "recomputed_gate_pass": recomputed_pass,
        "tolerance": tolerance,
    }

    report = {
        "status": "VERIFIED" if not errors else "FAILED",
        "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
        "error_count": len(errors),
        "errors": errors,
        "checks": checks,
    }
    if args.write_report:
        (run_dir / "independent_audit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
