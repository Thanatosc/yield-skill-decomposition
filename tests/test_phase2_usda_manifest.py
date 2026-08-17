from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

from scripts.build_phase2_usda_manifest import build_manifest, sha256_file
from src.ingest.usda_nass import public_query_params, yield_query_for_crop
from src.orchestration import claim_unit, complete_unit, initialize_run, set_run_state

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAPPINGS = {
    "IA": PROJECT_ROOT / "configs" / "iowa_county_crd_v2023.csv",
    "IL": PROJECT_ROOT / "configs" / "illinois_county_asd_v2009.csv",
}
STATE_FIPS = {"IA": "19", "IL": "17"}


def _mapping_rows(state: str) -> list[dict[str, str]]:
    with MAPPINGS[state].open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _fixture_row(
    state: str,
    crop: str,
    year: int,
    mapping: dict[str, str],
) -> dict[str, str]:
    query = yield_query_for_crop(state, crop, start_year=year, end_year=year)
    return {
        "year": str(year),
        "state_alpha": state,
        "state_fips_code": STATE_FIPS[state],
        "county_code": mapping["county_code"],
        "county_ansi": mapping["county_code"],
        "county_name": mapping["county_name"].upper(),
        "asd_code": mapping["quickstats_asd_code_expected"],
        "asd_desc": mapping.get("crd_name") or mapping.get("asd_name") or "",
        "source_desc": query.source_desc,
        "sector_desc": query.sector_desc,
        "group_desc": query.group_desc,
        "commodity_desc": query.commodity_desc,
        "class_desc": query.class_desc,
        "statisticcat_desc": query.statisticcat_desc,
        "agg_level_desc": query.agg_level_desc,
        "freq_desc": query.freq_desc,
        "short_desc": query.short_desc,
        "unit_desc": query.unit_desc,
        "prodn_practice_desc": query.prodn_practice_desc,
        "util_practice_desc": query.util_practice_desc,
        "domain_desc": query.domain_desc,
        "domaincat_desc": query.domaincat_desc,
        "reference_period_desc": query.reference_period_desc,
        "Value": str(100 + year - 2000),
        "CV (%)": "",
    }


def _normalized(raw: dict[str, str]) -> dict[str, object]:
    return {
        "year": int(raw["year"]),
        "state_alpha": raw["state_alpha"],
        "state_fips": raw["state_fips_code"],
        "county_name": raw["county_name"],
        "county_code": raw["county_code"],
        "county_fips": raw["state_fips_code"] + raw["county_code"],
        "asd_code": raw["asd_code"],
        "asd_desc": raw["asd_desc"],
        "source_desc": raw["source_desc"],
        "sector_desc": raw["sector_desc"],
        "group_desc": raw["group_desc"],
        "commodity_desc": raw["commodity_desc"],
        "class_desc": raw["class_desc"],
        "statisticcat_desc": raw["statisticcat_desc"],
        "agg_level_desc": raw["agg_level_desc"],
        "freq_desc": raw["freq_desc"],
        "short_desc": raw["short_desc"],
        "unit_desc": raw["unit_desc"],
        "prodn_practice_desc": raw["prodn_practice_desc"],
        "util_practice_desc": raw["util_practice_desc"],
        "domain_desc": raw["domain_desc"],
        "domaincat_desc": raw["domaincat_desc"],
        "reference_period_desc": raw["reference_period_desc"],
        "value": float(raw["Value"]),
        "value_raw": raw["Value"],
        "cv_percent": raw["CV (%)"],
    }


def test_consolidation_writes_four_raw_envelopes_and_full_panel_audits(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "usda_task"
    output = tmp_path / "usda_four_panel_manifest.json"
    units = [
        {
            "unit_id": f"usda_{state.lower()}_{crop}_{year}",
            "state": state,
            "crop": crop,
            "year": year,
            "mapping": str(MAPPINGS[state].relative_to(PROJECT_ROOT)),
        }
        for state in ("IA", "IL")
        for crop in ("corn", "soybeans")
        for year in range(2000, 2025)
    ]
    initialize_run(
        PROJECT_ROOT,
        run_dir,
        run_id="manifest_fixture",
        kind="phase2_usda_ingest",
        command=["fixture"],
        units=units,
    )
    set_run_state(run_dir, "RUNNING")
    for _ in units:
        unit = claim_unit(run_dir)
        assert unit is not None
        state = unit["metadata"]["state"]
        crop = unit["metadata"]["crop"]
        year = int(unit["metadata"]["year"])
        raw_rows = [
            _fixture_row(state, crop, year, mapping)
            for mapping in _mapping_rows(state)
        ]
        query = yield_query_for_crop(state, crop, start_year=year, end_year=year)
        raw_path = run_dir / "artifacts" / "raw" / f"{unit['unit_id']}.json"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(
            json.dumps(
                {
                    "retrieved_at": f"{year}-01-01T00:00:00+00:00",
                    "endpoint": "https://quickstats.nass.usda.gov/api/api_GET/",
                    "query": public_query_params(query),
                    "response": {
                        "data": raw_rows,
                        "request_strategy": "exact_year_requests",
                        "request_count": 1,
                        "requests": [
                            {
                                "year": year,
                                "query": public_query_params(query),
                                "response_row_count": len(raw_rows),
                                "returned_years": [year],
                            }
                        ],
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        audit_path = run_dir / "artifacts" / "audit" / f"{unit['unit_id']}.json"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(
            json.dumps(
                {
                    "query": {
                        "start_year": year,
                        "end_year": year,
                    },
                    "accessed_at": f"{year}-01-01T00:00:00+00:00",
                    "raw_file": {
                        "path": str(raw_path.relative_to(PROJECT_ROOT)),
                        "sha256": sha256_file(raw_path),
                    },
                    "live_gate": {
                        "status": "PASS",
                        "completeness_status": "COMPLETE",
                    },
                    "normalized_rows": [_normalized(row) for row in raw_rows],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        complete_unit(
            run_dir,
            unit["unit_id"],
            artifact=str(audit_path.relative_to(PROJECT_ROOT)),
            artifact_sha256=sha256_file(audit_path),
        )
    set_run_state(run_dir, "COMPLETED")

    with patch("scripts.build_phase2_usda_manifest.OUTPUT", output):
        manifest = build_manifest(run_dir, output)

    assert manifest["format"] == "phase2-usda-four-panel-manifest-v2"
    assert manifest["panel_count"] == 4
    for panel in manifest["panels"]:
        raw_path = PROJECT_ROOT / panel["raw_file"]["path"]
        audit_path = PROJECT_ROOT / panel["audit_path"]
        assert sha256_file(raw_path) == panel["raw_file"]["sha256"]
        assert sha256_file(audit_path) == panel["audit_sha256"]
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        assert audit["audit_scope"] == "full_25_year_state_crop_panel"
        assert audit["live_gate"]["status"] == "PASS"
        assert audit["county_year_contract"]["structural_coverage_status"] == "PASS"
        assert audit["district_crosscheck"]["coverage_status"] == "COMPLETE"
        assert len(audit["normalized_rows"]) == panel["expected_county_count"] * 25
