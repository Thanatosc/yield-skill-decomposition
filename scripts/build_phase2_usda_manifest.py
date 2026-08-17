"""Consolidate a completed USDA task into four immutable panel envelopes and audits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest.usda_nass import (
    QUICKSTATS_ENDPOINT,
    audit_response_scope,
    county_year_contract,
    crosscheck_crd_rows,
    evaluate_live_gate,
    normalize_yield_rows,
    partition_target_county_rows,
    public_query_params,
    summarize_rows,
    yield_query_for_crop,
)

OUTPUT = PROJECT_ROOT / "results" / "phase2" / "data" / "usda_four_panel_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


def _inside_project(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"USDA artifact must stay inside project root: {resolved}") from exc
    return resolved


def _project_path(value: object) -> Path:
    candidate = Path(str(value))
    return _inside_project(candidate if candidate.is_absolute() else PROJECT_ROOT / candidate)


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))


def _mapping_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"USDA mapping is empty: {path}")
    return rows


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary USDA output already exists: {temporary}")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _panel_paths(output: Path, state: str, crop: str) -> tuple[Path, Path]:
    stem = f"usda_{state.lower()}_{crop}_2000_2024"
    directory = output.parent / "usda_panels"
    return directory / f"{stem}.raw.json", directory / f"{stem}.audit.json"


def _load_completed_unit(unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    audit_path = _project_path(unit.get("artifact"))
    if not audit_path.is_file() or sha256_file(audit_path) != str(
        unit.get("artifact_sha256") or ""
    ).upper():
        raise ValueError(f"USDA unit artifact failed integrity check: {unit['unit_id']}")
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    if report.get("live_gate", {}).get("status") != "PASS":
        raise ValueError(f"USDA unit live gate failed: {unit['unit_id']}")
    raw_record = report.get("raw_file") or {}
    raw_path = _project_path(raw_record.get("path"))
    if not raw_path.is_file() or sha256_file(raw_path) != str(
        raw_record.get("sha256") or ""
    ).upper():
        raise ValueError(f"USDA unit raw envelope failed integrity check: {unit['unit_id']}")
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    if not isinstance(raw.get("response"), dict) or not isinstance(
        raw["response"].get("data"), list
    ):
        raise TypeError(f"USDA unit raw envelope is malformed: {unit['unit_id']}")
    return report, raw, audit_path, raw_path


def _build_panel(
    status: dict[str, Any],
    output: Path,
    *,
    state: str,
    crop: str,
) -> tuple[dict[str, Any], list[tuple[Path, bytes]]]:
    units = [
        unit
        for unit in status["units"]
        if str(unit["metadata"]["state"]).lower() == state.lower()
        and str(unit["metadata"]["crop"]).lower() == crop
    ]
    if len(units) != 25 or any(unit["state"] != "COMPLETED" for unit in units):
        raise ValueError(f"incomplete USDA panel: {state}/{crop}")
    units = sorted(units, key=lambda item: int(item["metadata"]["year"]))
    years = [int(unit["metadata"]["year"]) for unit in units]
    if years != list(range(2000, 2025)):
        raise ValueError(f"USDA panel year coverage mismatch: {state}/{crop}")

    mapping_values = {str(unit["metadata"]["mapping"]) for unit in units}
    if len(mapping_values) != 1:
        raise ValueError(f"USDA panel uses inconsistent mappings: {state}/{crop}")
    mapping_path = _project_path(mapping_values.pop())
    mapping = _mapping_rows(mapping_path)
    expected = [str(row["county_fips"]).zfill(5) for row in mapping]
    query = yield_query_for_crop(state, crop, start_year=2000, end_year=2024)

    raw_rows: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    accessed_at: list[str] = []
    source_units = []
    unit_normalized_rows: list[dict[str, Any]] = []
    for unit in units:
        report, raw, audit_path, raw_path = _load_completed_unit(unit)
        year = int(unit["metadata"]["year"])
        if report.get("query", {}).get("start_year") != year or report.get("query", {}).get(
            "end_year"
        ) != year:
            raise ValueError(f"USDA unit audit year mismatch: {unit['unit_id']}")
        response = raw["response"]
        raw_rows.extend(response["data"])
        requests.extend(response.get("requests") or [])
        unit_normalized_rows.extend(report.get("normalized_rows") or [])
        accessed_at.append(str(report.get("accessed_at") or raw.get("retrieved_at") or ""))
        source_units.append(
            {
                "year": year,
                "audit_path": _relative(audit_path),
                "audit_sha256": sha256_file(audit_path),
                "raw_path": _relative(raw_path),
                "raw_sha256": sha256_file(raw_path),
                "unit_completeness_status": report["live_gate"].get(
                    "completeness_status"
                ),
            }
        )

    response_scope = audit_response_scope(raw_rows, query)
    rows = normalize_yield_rows(raw_rows, query)
    rows, partition = partition_target_county_rows(rows, expected)
    canonical = lambda items: sorted(
        items,
        key=lambda row: (
            int(row["year"]),
            str(row.get("county_fips") or ""),
            str(row.get("value_raw") or ""),
        ),
    )
    if canonical(rows) != canonical(unit_normalized_rows):
        raise ValueError(f"USDA raw/audit normalized row mismatch: {state}/{crop}")
    county_year = county_year_contract(rows, query, expected_counties=expected)
    district_crosscheck = crosscheck_crd_rows(
        rows,
        mapping,
        require_all_expected=True,
    )
    live_gate = evaluate_live_gate(
        response_scope,
        county_year,
        district_crosscheck,
        require_structural_coverage=True,
    )

    raw_path, audit_path = _panel_paths(output, state, crop)
    raw_envelope = {
        "format": "phase2-usda-panel-raw-v1",
        "retrieved_at_first": min(accessed_at),
        "retrieved_at_last": max(accessed_at),
        "endpoint": QUICKSTATS_ENDPOINT,
        "query": public_query_params(query),
        "response": {
            "data": raw_rows,
            "request_strategy": "consolidated_exact_year_work_units",
            "request_count": len(requests),
            "requests": requests,
        },
        "source_units": source_units,
        "credential_values_persisted": False,
    }
    raw_bytes = _json_bytes(raw_envelope)
    raw_sha256 = _sha256_bytes(raw_bytes)
    audit = summarize_rows(rows, query)
    audit.update(
        {
            "format": "phase2-usda-panel-audit-v1",
            "audit_scope": "full_25_year_state_crop_panel",
            "accessed_at_first": min(accessed_at),
            "accessed_at_last": max(accessed_at),
            "source": {
                "provider": "USDA National Agricultural Statistics Service",
                "product": "Quick Stats",
                "endpoint": QUICKSTATS_ENDPOINT,
                "query": public_query_params(query),
            },
            "mapping": {
                "path": _relative(mapping_path),
                "sha256": sha256_file(mapping_path),
                "expected_county_count": len(expected),
            },
            "raw_file": {
                "path": _relative(raw_path),
                "size_bytes": len(raw_bytes),
                "sha256": raw_sha256,
            },
            "source_units": source_units,
            "response_scope": response_scope,
            "county_partition": partition,
            "county_year_contract": county_year,
            "district_crosscheck": district_crosscheck,
            "live_gate": live_gate,
            "normalized_rows": rows,
            "credential_values_persisted": False,
        }
    )
    audit_bytes = _json_bytes(audit)
    if live_gate["status"] != "PASS":
        failures = ", ".join(live_gate["hard_failures"])
        raise ValueError(f"USDA consolidated panel gate failed for {state}/{crop}: {failures}")
    panel = {
        "state": state.upper(),
        "crop": crop,
        "years": [2000, 2024],
        "unit_count": len(units),
        "raw_file": {
            "path": _relative(raw_path),
            "sha256": raw_sha256,
            "size_bytes": len(raw_bytes),
        },
        "audit_path": _relative(audit_path),
        "audit_sha256": _sha256_bytes(audit_bytes),
        "row_count": len(rows),
        "observed_county_count": county_year["observed_county_count"],
        "expected_county_count": county_year["expected_county_count"],
        "completeness_status": live_gate["completeness_status"],
        "missing_county_year_count": county_year["missing_county_year_count"],
        "missing_value_count": county_year["missing_value_count"],
        "source_units": source_units,
    }
    return panel, [(raw_path, raw_bytes), (audit_path, audit_bytes)]


def build_manifest(run_dir: Path, output: Path = OUTPUT) -> dict[str, Any]:
    run_dir = _inside_project(run_dir)
    output = _inside_project(output)
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    if status.get("kind") != "phase2_usda_ingest" or status.get("state") != "COMPLETED":
        raise ValueError("USDA task must be COMPLETED before consolidation")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite USDA panel manifest: {output}")

    panels = []
    pending_writes: list[tuple[Path, bytes]] = []
    for state in ("IA", "IL"):
        for crop in ("corn", "soybeans"):
            panel, writes = _build_panel(
                status,
                output,
                state=state,
                crop=crop,
            )
            panels.append(panel)
            pending_writes.extend(writes)
    collisions = [str(path) for path, _ in pending_writes if path.exists()]
    if collisions:
        raise FileExistsError(f"refusing to overwrite USDA panel files: {collisions}")

    manifest = {
        "format": "phase2-usda-four-panel-manifest-v2",
        "run_id": status["run_id"],
        "panel_count": len(panels),
        "panels": panels,
        "credential_values_persisted": False,
    }
    for path, payload in pending_writes:
        _atomic_bytes(path, payload)
    _atomic_bytes(output, _json_bytes(manifest))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = build_manifest(
        PROJECT_ROOT / "results" / "phase2" / "tasks" / args.run_id,
        args.output,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
