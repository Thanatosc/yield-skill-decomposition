"""Convert a legacy inline area-weight JSON into the compact NPZ manifest format."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.area_weighted_weather import GridWeight, sha256_file, weights_checksum


def _inside_project(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"output must stay inside project root: {resolved}") from exc
    return resolved


def compact_manifest(source: Path, output: Path) -> dict[str, Any]:
    source = source.resolve()
    output = _inside_project(output)
    if source == output:
        raise ValueError("source and output must differ; legacy artifacts are immutable")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite compact manifest: {output}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    rows = payload.get("weights") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("source must contain a non-empty inline weights list")
    weights = [
        GridWeight(
            county_fips=str(row["county_fips"]).zfill(5),
            x_index=int(row["x_index"]),
            y_index=int(row["y_index"]),
            x_center_m=float(row["x_center_m"]),
            y_center_m=float(row["y_center_m"]),
            intersection_area_m2=float(row["intersection_area_m2"]),
            normalized_weight=float(row["normalized_weight"]),
        )
        for row in rows
    ]
    original_checksum = str((payload.get("manifest") or {}).get("weights_sha256") or "")
    computed_checksum = weights_checksum(weights)
    if original_checksum and original_checksum.upper() != computed_checksum:
        raise ValueError("legacy inline weight checksum does not match decoded rows")

    matrix_path = output.with_suffix(".weights.npz")
    if matrix_path.exists():
        raise FileExistsError(f"refusing to overwrite compact matrix: {matrix_path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix_temporary = matrix_path.with_suffix(matrix_path.suffix + ".tmp")
    with matrix_temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            county_fips=np.asarray([item.county_fips for item in weights], dtype="U5"),
            x_index=np.asarray([item.x_index for item in weights], dtype=np.int32),
            y_index=np.asarray([item.y_index for item in weights], dtype=np.int32),
            x_center_m=np.asarray([item.x_center_m for item in weights], dtype=np.float64),
            y_center_m=np.asarray([item.y_center_m for item in weights], dtype=np.float64),
            intersection_area_m2=np.asarray(
                [item.intersection_area_m2 for item in weights], dtype=np.float64
            ),
            normalized_weight=np.asarray(
                [item.normalized_weight for item in weights], dtype=np.float64
            ),
        )
    os.replace(matrix_temporary, matrix_path)

    compact = {key: value for key, value in payload.items() if key != "weights"}
    compact["weights_file"] = matrix_path.name
    compact.setdefault("manifest", {}).update(
        {
            "weights_sha256": computed_checksum,
            "weights_file_sha256": sha256_file(matrix_path),
            "weights_file_size_bytes": matrix_path.stat().st_size,
            "compacted_from": str(source.relative_to(PROJECT_ROOT)),
            "compacted_from_sha256": sha256_file(source),
        }
    )
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(compact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    return compact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compact = compact_manifest(args.source, args.output)
    print(json.dumps(compact["manifest"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
