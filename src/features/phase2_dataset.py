"""Join audited USDA targets, Daymet features, and versioned geography for Phase 2."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _inside_project(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Phase 2 panel artifact must stay inside project root: {resolved}") from exc
    return resolved


def _relative(root: Path, path: Path) -> str:
    return str(path.resolve().relative_to(root))


def _mapping(path: Path, state_alpha: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    name_column = "crd_name" if "crd_name" in frame else "asd_name"
    abbr_column = "crd_abbr" if "crd_abbr" in frame else "asd_abbr"
    number_column = "crd_number" if "crd_number" in frame else "asd_number"
    output = frame[["county_fips", "county_name", abbr_column, number_column, name_column]].copy()
    output.columns = ["county_fips", "county_name", "ag_district", "ag_district_number", "ag_district_name"]
    output["county_fips"] = output["county_fips"].astype(str).str.zfill(5)
    output["state_alpha"] = state_alpha
    return output


def build_phase2_panel(
    project_root: Path,
    *,
    usda_manifest_path: Path | None = None,
    weather_features_path: Path | None = None,
    weight_manifest_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = project_root.resolve()
    usda_manifest_path = usda_manifest_path or root / "results" / "phase2" / "data" / "usda_four_panel_manifest.json"
    weather_features_path = weather_features_path or root / "data" / "processed" / "phase2" / "county_year_weather_features.csv"
    weight_manifest_path = weight_manifest_path or root / "results" / "phase2" / "preflight" / "area_weights_ia_il_2024.json"
    manifest = json.loads(usda_manifest_path.read_text(encoding="utf-8"))
    target_rows = []
    for panel in manifest["panels"]:
        state = str(panel["state"])
        crop = str(panel["crop"])
        audit_paths = (
            [panel["audit_path"]]
            if panel.get("audit_path")
            else [artifact["audit_path"] for artifact in panel["artifacts"]]
        )
        for audit_path in audit_paths:
            audit = json.loads((root / audit_path).read_text(encoding="utf-8"))
            target_rows.extend(
                {
                    "county_fips": str(row["county_fips"]).zfill(5),
                    "state_alpha": state,
                    "crop": crop,
                    "year": int(row["year"]),
                    "yield": float(row["value"]),
                }
                for row in audit["normalized_rows"]
                if row["value"] is not None
            )
    target = pd.DataFrame(target_rows)
    if target.empty or target.duplicated(["state_alpha", "crop", "county_fips", "year"]).any():
        raise ValueError("audited USDA target table is empty or duplicated")
    weather = pd.read_csv(weather_features_path, dtype={"county_fips": str})
    weather["county_fips"] = weather["county_fips"].str.zfill(5)
    mappings = pd.concat(
        [
            _mapping(root / "configs" / "iowa_county_crd_v2023.csv", "IA"),
            _mapping(root / "configs" / "illinois_county_asd_v2009.csv", "IL"),
        ],
        ignore_index=True,
    )
    weight_manifest = json.loads(weight_manifest_path.read_text(encoding="utf-8"))
    names = (weight_manifest.get("manifest") or {}).get("geometry", {}).get("county_names", {})
    internal_points = (
        (weight_manifest.get("manifest") or {})
        .get("geometry", {})
        .get("county_internal_points", {})
    )
    coordinates = pd.DataFrame(
        [
            {
                "county_fips": str(county).zfill(5),
                "latitude": float(point["latitude"]),
                "longitude": float(point["longitude"]),
            }
            for county, point in internal_points.items()
        ]
    )
    if coordinates.empty:
        raise ValueError(
            "formal weight manifest lacks county internal latitude/longitude; "
            "rebuild weights with centroid metadata before formal Phase 2"
        )
    panel = (
        target.merge(weather, on=["county_fips", "year"], how="left", validate="many_to_one")
        .merge(mappings, on=["county_fips", "state_alpha"], how="left", validate="many_to_one")
        .merge(coordinates, on="county_fips", how="left", validate="many_to_one")
        .sort_values(["crop", "state_alpha", "year", "county_fips"], kind="stable")
        .reset_index(drop=True)
    )
    if panel.isna().any().any():
        raise ValueError(f"Phase 2 panel has missing columns: {panel.columns[panel.isna().any()].tolist()}")
    if set(names) != set(mappings["county_fips"]):
        raise ValueError("formal geometry county names do not cover the frozen 201 counties")
    panel["row_id"] = (
        panel["state_alpha"] + "_" + panel["crop"] + "_" + panel["county_fips"] + "_" + panel["year"].astype(str)
    )
    feature_columns = [
        "year",
        "latitude",
        "longitude",
        *[
            column
            for column in weather.columns
            if column not in {"county_fips", "year"}
        ],
    ]
    return panel, {
        "row_count": len(panel),
        "county_count": int(panel["county_fips"].nunique()),
        "feature_columns": feature_columns,
        "excluded_features": ["county_fips", "state_alpha", "ag_district", "historical_yield_lags"],
        "target_imputation": "prohibited",
        "observed_targets_only": True,
    }


def persist_phase2_panel(
    project_root: Path,
    *,
    output_csv: Path,
    usda_manifest_path: Path | None = None,
    weather_features_path: Path | None = None,
    weight_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Build and atomically persist the frozen observed-target Phase 2 panel."""

    root = project_root.resolve()
    usda_manifest_path = usda_manifest_path or (
        root / "results" / "phase2" / "data" / "usda_four_panel_manifest.json"
    )
    weather_features_path = weather_features_path or (
        root / "data" / "processed" / "phase2" / "county_year_weather_features.csv"
    )
    weight_manifest_path = weight_manifest_path or (
        root / "results" / "phase2" / "preflight" / "area_weights_ia_il_2024.json"
    )
    output_csv = _inside_project(root, output_csv)
    manifest_path = output_csv.with_suffix(".manifest.json")
    if output_csv.exists() or manifest_path.exists():
        collisions = [str(path) for path in (output_csv, manifest_path) if path.exists()]
        raise FileExistsError(f"refusing to overwrite Phase 2 panel artifacts: {collisions}")

    panel, build_manifest = build_phase2_panel(
        root,
        usda_manifest_path=usda_manifest_path,
        weather_features_path=weather_features_path,
        weight_manifest_path=weight_manifest_path,
    )
    if not panel["row_id"].is_unique:
        raise ValueError("Phase 2 panel row_id values must be unique")
    if panel.isna().any().any():
        raise ValueError("Phase 2 panel cannot contain missing cells")

    source_paths = {
        "usda_manifest": usda_manifest_path,
        "weather_features": weather_features_path,
        "weather_manifest": weather_features_path.with_suffix(".manifest.json"),
        "weight_manifest": weight_manifest_path,
        "iowa_district_mapping": root / "configs" / "iowa_county_crd_v2023.csv",
        "illinois_district_mapping": root / "configs" / "illinois_county_asd_v2009.csv",
    }
    missing_sources = [str(path) for path in source_paths.values() if not path.is_file()]
    if missing_sources:
        raise FileNotFoundError(f"missing Phase 2 panel sources: {missing_sources}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = output_csv.with_suffix(output_csv.suffix + ".tmp")
    temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    if temporary_csv.exists() or temporary_manifest.exists():
        raise FileExistsError("temporary Phase 2 panel artifact already exists")
    panel.to_csv(temporary_csv, index=False)
    output_sha256 = sha256_file(temporary_csv)
    state_crop_rows = {
        f"{state}/{crop}": int(count)
        for (state, crop), count in panel.groupby(["state_alpha", "crop"], sort=True).size().items()
    }
    manifest = {
        "format": "phase2-observed-target-panel-v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "output": _relative(root, output_csv),
        "output_sha256": output_sha256,
        "row_count": len(panel),
        "column_count": len(panel.columns),
        "columns": list(panel.columns),
        "county_count": int(panel["county_fips"].nunique()),
        "year_min": int(panel["year"].min()),
        "year_max": int(panel["year"].max()),
        "state_crop_rows": state_crop_rows,
        "row_id_unique": bool(panel["row_id"].is_unique),
        "missing_cell_count": int(panel.isna().sum().sum()),
        "feature_columns": build_manifest["feature_columns"],
        "excluded_features": build_manifest["excluded_features"],
        "target_imputation": build_manifest["target_imputation"],
        "observed_targets_only": build_manifest["observed_targets_only"],
        "source_artifacts": [
            {
                "role": role,
                "path": _relative(root, path),
                "sha256": sha256_file(path),
            }
            for role, path in source_paths.items()
        ],
    }
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_csv, output_csv)
    os.replace(temporary_manifest, manifest_path)
    return manifest
