"""Real Phase 2 ingestion work units with atomic, auditable artifacts."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.features.phase2_weather import write_county_daily_artifact
from src.ingest.daymet_grid import (
    SparseCountyWeightPlan,
    aggregate_counties_for_variable_year,
    load_sparse_weight_plan,
)
from src.ingest.usda_nass import (
    audit_response_scope,
    build_live_report,
    county_year_contract,
    crosscheck_crd_rows,
    evaluate_live_gate,
    fetch_quickstats_by_year,
    normalize_yield_rows,
    partition_target_county_rows,
    yield_query_for_crop,
)

_WEIGHT_PLAN_CACHE: dict[Path, tuple[SparseCountyWeightPlan, dict[str, Any]]] = {}


def _mapping_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable work-unit artifact: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _cached_weight_plan(
    path: Path,
) -> tuple[SparseCountyWeightPlan, dict[str, Any]]:
    resolved = path.resolve()
    cached = _WEIGHT_PLAN_CACHE.get(resolved)
    if cached is None:
        cached = load_sparse_weight_plan(resolved)
        _WEIGHT_PLAN_CACHE[resolved] = cached
    return cached


def run_usda_unit(project_root: Path, run_dir: Path, unit: dict[str, Any]) -> Path:
    metadata = unit["metadata"]
    state = str(metadata["state"]).upper()
    crop = str(metadata["crop"]).lower()
    year = int(metadata["year"])
    query = yield_query_for_crop(state, crop, start_year=year, end_year=year)
    payload = fetch_quickstats_by_year(query)
    accessed_at = datetime.now(UTC).isoformat()
    raw_path = run_dir / "artifacts" / "raw" / f"usda_{state.lower()}_{crop}_{year}.json"
    raw_envelope = {
        "retrieved_at": accessed_at,
        "endpoint": "https://quickstats.nass.usda.gov/api/api_GET/",
        "query": {key: value for key, value in payload["requests"][0]["query"].items()},
        "response": payload,
    }
    _atomic_json(raw_path, raw_envelope)

    mapping_path = project_root / str(metadata["mapping"])
    mapping = _mapping_rows(mapping_path)
    expected = [str(row["county_fips"]).zfill(5) for row in mapping]
    response_scope = audit_response_scope(payload["data"], query)
    rows = normalize_yield_rows(payload["data"], query)
    rows, partition = partition_target_county_rows(rows, expected)
    county_year = county_year_contract(rows, query, expected_counties=expected)
    district_crosscheck = crosscheck_crd_rows(
        rows,
        mapping,
        require_all_expected=False,
    )
    report = build_live_report(rows, query, raw_path=raw_path, accessed_at=accessed_at)
    report.update(
        {
            "response_scope": response_scope,
            "county_partition": partition,
            "county_year_contract": county_year,
            "district_crosscheck": district_crosscheck,
            "live_gate": evaluate_live_gate(
                response_scope,
                county_year,
                district_crosscheck,
                require_structural_coverage=False,
            ),
            "audit_scope": "exact_year_work_unit",
            "normalized_rows": rows,
        }
    )
    report_path = run_dir / "artifacts" / "audit" / f"usda_{state.lower()}_{crop}_{year}.json"
    _atomic_json(report_path, report)
    if report["live_gate"]["status"] != "PASS":
        raise RuntimeError(f"USDA live gate failed for {state}/{crop}/{year}")
    return report_path


def run_daymet_unit(
    project_root: Path,
    run_dir: Path,
    unit: dict[str, Any],
    *,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    metadata = unit["metadata"]
    variable = str(metadata["variable"])
    year = int(metadata["year"])
    weight_path = project_root / str(metadata["weight_manifest"])
    weights, weight_manifest = _cached_weight_plan(weight_path)
    county_values, report = aggregate_counties_for_variable_year(
        variable,
        year,
        None,
        weights,
        batch_days=int(metadata.get("batch_days", 16)),
        progress=progress,
    )
    report.update(
        {
            "weight_manifest": str(weight_path.relative_to(project_root)),
            "weight_matrix_sha256": weight_manifest.get("weights_file_sha256"),
        }
    )
    output = run_dir / "artifacts" / "daymet_daily" / f"{variable}_{year}.npz"
    sidecar, _ = write_county_daily_artifact(
        output,
        variable=variable,
        year=year,
        county_values=county_values,
        source_report=report,
    )
    return sidecar
