from __future__ import annotations

import json
import tempfile
from pathlib import Path

from scripts.compact_phase2_weight_manifest import compact_manifest
from src.ingest.daymet_grid import load_weight_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = PROJECT_ROOT / ".tmp"


def test_legacy_inline_manifest_compacts_without_changing_weights() -> None:
    payload = {
        "manifest": {"status": "PASS_SMOKE_ONLY"},
        "county_reports": [{"county_fips": "17001"}],
        "weights": [
            {
                "county_fips": "17001",
                "x_index": 4,
                "y_index": 5,
                "x_center_m": 1000.0,
                "y_center_m": 2000.0,
                "intersection_area_m2": 500000.0,
                "normalized_weight": 1.0,
            }
        ],
    }
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        root = Path(temporary)
        source = root / "legacy.json"
        output = root / "compact.json"
        source.write_text(json.dumps(payload), encoding="utf-8")
        compact_manifest(source, output)
        weights, manifest = load_weight_manifest(output)
    assert weights["17001"][0].normalized_weight == 1.0
    assert manifest["weights_file_sha256"]
    assert manifest["compacted_from_sha256"]
