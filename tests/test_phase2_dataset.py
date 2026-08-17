from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.features.phase2_dataset import persist_phase2_panel, sha256_file


def test_persist_phase2_panel_writes_auditable_csv_and_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path
    source_paths = {
        "results/phase2/data/usda_four_panel_manifest.json": "{}\n",
        "data/processed/phase2/county_year_weather_features.csv": "county_fips,year\n",
        "data/processed/phase2/county_year_weather_features.manifest.json": "{}\n",
        "results/phase2/preflight/area_weights_ia_il_2024.json": "{}\n",
        "configs/iowa_county_crd_v2023.csv": "county_fips\n19001\n",
        "configs/illinois_county_asd_v2009.csv": "county_fips\n17001\n",
    }
    for relative, content in source_paths.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    panel = pd.DataFrame(
        [
            {
                "county_fips": "19001",
                "state_alpha": "IA",
                "crop": "corn",
                "year": 2000,
                "yield": 100.0,
                "county_name": "Adair",
                "ag_district": "70",
                "ag_district_number": "7",
                "ag_district_name": "Southwest",
                "latitude": 41.0,
                "longitude": -94.0,
                "x1": 1.0,
                "row_id": "IA_corn_19001_2000",
            }
        ]
    )
    build_manifest = {
        "feature_columns": ["year", "latitude", "longitude", "x1"],
        "excluded_features": ["county_fips"],
        "target_imputation": "prohibited",
        "observed_targets_only": True,
    }
    monkeypatch.setattr(
        "src.features.phase2_dataset.build_phase2_panel",
        lambda *args, **kwargs: (panel, build_manifest),
    )
    output = root / "data" / "processed" / "phase2" / "phase2_observed_panel.csv"
    manifest = persist_phase2_panel(root, output_csv=output)
    manifest_path = output.with_suffix(".manifest.json")
    persisted = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest == persisted
    assert persisted["format"] == "phase2-observed-target-panel-v1"
    assert persisted["row_count"] == 1
    assert persisted["row_id_unique"] is True
    assert persisted["missing_cell_count"] == 0
    assert persisted["output_sha256"] == sha256_file(output)
