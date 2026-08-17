"""Assemble completed Daymet work units into the frozen county-year feature table."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.features.phase2_weather import PRIMARY_VARIABLES, build_county_year_weather_features


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def build_weather_feature_table(
    project_root: Path,
    *,
    daymet_run_dir: Path,
    output_csv: Path,
    protocol_path: Path | None = None,
) -> dict[str, Any]:
    root = project_root.resolve()
    protocol_path = protocol_path or root / "configs" / "phase2_protocol_freeze_v0.1.yaml"
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    start_year, end_year = (int(value) for value in protocol["scope"]["years"])
    windows = protocol["features"]["windows"]
    frames = []
    artifacts = []
    for year in range(start_year, end_year + 1):
        variable_paths = {
            variable: daymet_run_dir / "artifacts" / "daymet_daily" / f"{variable}_{year}.npz"
            for variable in PRIMARY_VARIABLES
        }
        missing = [str(path) for path in variable_paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing completed Daymet unit artifacts for {year}: {missing}")
        frames.append(build_county_year_weather_features(variable_paths, year=year, windows=windows))
        artifacts.extend(
            {
                "variable": variable,
                "year": year,
                "path": str(path.relative_to(root)),
                "sha256": sha256_file(path),
                "sidecar_sha256": sha256_file(path.with_suffix(".json")),
            }
            for variable, path in variable_paths.items()
        )
    table = pd.concat(frames, ignore_index=True).sort_values(
        ["year", "county_fips"], kind="stable"
    )
    if table.duplicated(["county_fips", "year"]).any():
        raise ValueError("weather feature table contains duplicate county-years")
    if len(table) != 201 * (end_year - start_year + 1):
        raise ValueError("weather feature table does not cover all 201 counties and years")
    if table.isna().any().any():
        raise ValueError("weather feature table contains missing values")
    output_csv = output_csv.resolve()
    try:
        output_csv.relative_to(root)
    except ValueError as exc:
        raise ValueError("weather feature output must stay inside project root") from exc
    if output_csv.exists():
        raise FileExistsError(f"refusing to overwrite weather feature table: {output_csv}")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_csv.with_suffix(output_csv.suffix + ".tmp")
    table.to_csv(temporary, index=False)
    os.replace(temporary, output_csv)
    manifest = {
        "format": "phase2-county-year-weather-features-v1",
        "row_count": len(table),
        "county_count": int(table["county_fips"].nunique()),
        "year_min": int(table["year"].min()),
        "year_max": int(table["year"].max()),
        "feature_columns": [column for column in table if column not in {"county_fips", "year"}],
        "output": str(output_csv.relative_to(root)),
        "output_sha256": sha256_file(output_csv),
        "source_artifacts": artifacts,
        "aggregation_order": protocol["weather"]["aggregation_order"],
    }
    manifest_path = output_csv.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
