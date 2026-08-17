"""Independently audit a completed Phase 1 result directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SUBSET_ROWS = {
    "primary": 2391,
    "complete_counties_all_years": 1200,
    "balanced_prefix_all_counties": 1485,
}
MODELS = ("ridge", "xgboost")
SEEDS = (11, 22, 33, 44, 55)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON object: {path}")
    return payload


def mse(frame: pd.DataFrame) -> float:
    return float(np.mean((frame["prediction"] - frame["yield"]) ** 2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    errors: list[str] = []
    summary: dict[str, Any] = {}

    for subset, expected_rows in SUBSET_ROWS.items():
        panel = pd.read_csv(root / "subsets" / subset / "panel.csv", dtype={"county_fips": str})
        if len(panel) != expected_rows or panel["row_id"].nunique() != expected_rows:
            errors.append(f"{subset}: panel row identity failure")
        subset_summary: dict[str, Any] = {}
        for model in MODELS:
            entries: list[dict[str, float | int]] = []
            for seed in SEEDS:
                model_dir = root / "subsets" / subset / "models" / model / f"seed_{seed}"
                predictions = {
                    scheme: pd.read_csv(model_dir / f"oof_{scheme}.csv", dtype={"county_fips": str})
                    for scheme in ("S0_matched_to_S1", "S1", "S1_matched_to_S3", "S3")
                }
                for scheme, frame in predictions.items():
                    if len(frame) != expected_rows or frame["row_id"].nunique() != expected_rows:
                        errors.append(f"{subset}/{model}/{seed}/{scheme}: OOF coverage failure")
                    if not np.isfinite(frame[["yield", "prediction"]].to_numpy()).all():
                        errors.append(f"{subset}/{model}/{seed}/{scheme}: non-finite prediction")
                if set(predictions["S0_matched_to_S1"]["row_id"]) != set(predictions["S1"]["row_id"]):
                    errors.append(f"{subset}/{model}/{seed}: G01 common-row failure")
                if set(predictions["S1_matched_to_S3"]["row_id"]) != set(predictions["S3"]["row_id"]):
                    errors.append(f"{subset}/{model}/{seed}: G13 common-row failure")
                g01 = (mse(predictions["S1"]) - mse(predictions["S0_matched_to_S1"])) / mse(
                    predictions["S0_matched_to_S1"]
                )
                g13 = (mse(predictions["S3"]) - mse(predictions["S1_matched_to_S3"])) / mse(
                    predictions["S1_matched_to_S3"]
                )
                stored = load_json(model_dir / "summary.json")
                if not np.isclose(g01, stored["G01"], rtol=0, atol=1e-12):
                    errors.append(f"{subset}/{model}/{seed}: G01 mismatch")
                if not np.isclose(g13, stored["G13"], rtol=0, atol=1e-12):
                    errors.append(f"{subset}/{model}/{seed}: G13 mismatch")
                entries.append({"seed": seed, "G01": g01, "G13": g13})

            subset_summary[model] = {
                gap: {
                    "values": [float(item[gap]) for item in entries],
                    "mean": float(np.mean([item[gap] for item in entries])),
                    "positive_seed_count": sum(float(item[gap]) > 0 for item in entries),
                }
                for gap in ("G01", "G13")
            }
        summary[subset] = subset_summary

    for subset in SUBSET_ROWS:
        panel = pd.read_csv(root / "subsets" / subset / "panel.csv", dtype={"county_fips": str})
        years = panel["year"].to_numpy()
        blocks = panel["crd_abbr"].astype(str).to_numpy()
        for seed in SEEDS:
            split_dir = root / "subsets" / subset / "splits" / f"seed_{seed}"
            for scheme in ("S1", "S3", "S1_matched_to_S3", "S0_matched_to_S1"):
                payload = load_json(split_dir / f"{scheme}.json")
                counts = np.zeros(len(panel), dtype=int)
                for fold in payload["folds"]:
                    train = np.asarray(fold["train_index"], dtype=int)
                    test = np.asarray(fold["test_index"], dtype=int)
                    counts[test] += 1
                    if np.intersect1d(train, test).size:
                        errors.append(f"{subset}/{seed}/{scheme}: train-test overlap")
                    metadata = fold["metadata"]
                    if scheme == "S1":
                        held = metadata["held_out_year"]
                        if np.any(years[train] == held) or np.any(years[test] != held):
                            errors.append(f"{subset}/{seed}/S1: year leakage")
                    elif scheme == "S3":
                        held_year = metadata["held_out_year"]
                        held_block = metadata["held_out_spatial_block"]
                        if np.any(years[train] == held_year) or np.any(blocks[train] == held_block):
                            errors.append(f"{subset}/{seed}/S3: outer-train leakage")
                        if np.any(years[test] != held_year) or np.any(blocks[test] != held_block):
                            errors.append(f"{subset}/{seed}/S3: test identity failure")
                    elif scheme == "S1_matched_to_S3":
                        if np.any(years[train] == metadata["held_out_year"]):
                            errors.append(f"{subset}/{seed}/S1-matched: year leakage")
                        if len(train) != metadata["requested_training_size"]:
                            errors.append(f"{subset}/{seed}/S1-matched: training-size mismatch")
                    elif scheme == "S0_matched_to_S1":
                        if np.any(years[test] != metadata["held_out_test_year"]):
                            errors.append(f"{subset}/{seed}/S0-matched: test-year identity failure")
                        if len(train) != metadata["requested_training_size"]:
                            errors.append(f"{subset}/{seed}/S0-matched: training-size mismatch")
                if not np.all(counts == 1):
                    errors.append(f"{subset}/{seed}/{scheme}: folds do not partition test rows")

    report = {
        "audit_version": "phase1-independent-audit-v1",
        "run_directory": str(root),
        "verification_status": "VERIFIED" if not errors else "FAILED",
        "errors": errors,
        "independent_gap_summary": summary,
        "checks": {
            "oof_row_identity": "PASS" if not errors else "SEE_ERRORS",
            "common_rows_for_primary_contrasts": "PASS" if not errors else "SEE_ERRORS",
            "outer_split_leakage": "PASS" if not errors else "SEE_ERRORS",
            "matched_training_sizes": "PASS" if not errors else "SEE_ERRORS",
            "stored_gap_recalculation": "PASS" if not errors else "SEE_ERRORS",
        },
    }
    output = args.output or root / "independent_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
