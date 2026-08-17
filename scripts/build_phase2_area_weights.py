"""Build an auditable county-to-Daymet exact area-weight manifest."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.area_weighted_weather import (
    build_county_grid_weights,
    load_census_county_zip,
    load_county_geometries,
    sha256_file,
    validate_weight_reports,
    weights_checksum,
)

DAYMET_X = np.arange(-4560250.0, 3252750.0 + 1.0, 1000.0)
DAYMET_Y = np.arange(4984000.0, -3090000.0 - 1.0, -1000.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--states", nargs="+", default=["17", "19"])
    parser.add_argument(
        "--smoke-nonformal-geometry",
        action="store_true",
        help="allow a non-2024 GeoJSON for code-only smoke validation",
    )
    args = parser.parse_args()
    geometry_path = args.geometry.resolve()
    output = args.output.resolve()
    try:
        output.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError("output must stay inside the project root") from exc
    if output.exists():
        raise FileExistsError(f"refusing to overwrite area-weight manifest: {output}")
    if geometry_path.suffix.lower() == ".zip":
        counties, geometry_manifest = load_census_county_zip(
            geometry_path, state_fips=args.states
        )
        formal_geometry = "2024" in geometry_path.name
    elif geometry_path.suffix.lower() in {".json", ".geojson"}:
        if not args.smoke_nonformal_geometry:
            parser.error("GeoJSON inputs require --smoke-nonformal-geometry")
        counties, geometry_manifest = load_county_geometries(
            geometry_path, state_fips=args.states
        )
        formal_geometry = False
    else:
        parser.error("--geometry must be an official Census ZIP or smoke GeoJSON")

    all_weights = []
    reports = []
    for number, (county_fips, geometry) in enumerate(counties.items(), start=1):
        weights, report = build_county_grid_weights(
            county_fips, geometry, DAYMET_X, DAYMET_Y
        )
        all_weights.extend(weights)
        reports.append(report)
        print(
            f"[{number}/{len(counties)}] {county_fips}: "
            f"cells={report['grid_cell_count']} coverage={report['coverage_fraction']:.8f}",
            flush=True,
        )
    gate = validate_weight_reports(reports)
    status = "PASS_FORMAL" if formal_geometry and gate["status"] == "PASS" else "PASS_SMOKE_ONLY"
    payload = {
        "manifest": {
            "status": status if gate["status"] == "PASS" else "FAIL",
            "formal_phase2_eligible": bool(formal_geometry and gate["status"] == "PASS"),
            "geometry": geometry_manifest,
            "states": [str(value).zfill(2) for value in args.states],
            "daymet_grid": {
                "x_start": float(DAYMET_X[0]),
                "x_end": float(DAYMET_X[-1]),
                "x_count": len(DAYMET_X),
                "y_start": float(DAYMET_Y[0]),
                "y_end": float(DAYMET_Y[-1]),
                "y_count": len(DAYMET_Y),
                "cell_size_m": 1000.0,
            },
            "weight_gate": gate,
            "weight_row_count": len(all_weights),
            "weights_sha256": weights_checksum(all_weights),
            "credential_values_persisted": False,
        },
        "county_reports": reports,
    }
    weights_path = output.with_suffix(".weights.npz")
    if weights_path.exists():
        raise FileExistsError(f"refusing to overwrite area-weight matrix: {weights_path}")
    payload["weights_file"] = weights_path.name
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix_temporary = weights_path.with_suffix(weights_path.suffix + ".tmp")
    with matrix_temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            county_fips=np.asarray([item.county_fips for item in all_weights], dtype="U5"),
            x_index=np.asarray([item.x_index for item in all_weights], dtype=np.int32),
            y_index=np.asarray([item.y_index for item in all_weights], dtype=np.int32),
            x_center_m=np.asarray([item.x_center_m for item in all_weights], dtype=np.float64),
            y_center_m=np.asarray([item.y_center_m for item in all_weights], dtype=np.float64),
            intersection_area_m2=np.asarray(
                [item.intersection_area_m2 for item in all_weights], dtype=np.float64
            ),
            normalized_weight=np.asarray(
                [item.normalized_weight for item in all_weights], dtype=np.float64
            ),
        )
    os.replace(matrix_temporary, weights_path)
    payload["manifest"]["weights_file_sha256"] = sha256_file(weights_path)
    payload["manifest"]["weights_file_size_bytes"] = weights_path.stat().st_size
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps(payload["manifest"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
