"""Fail-closed preflight for the frozen Phase 2 formal model matrix.

The script never launches experiments.  It prints ``READY_FOR_FORMAL_PHASE2``
only when every mandatory local artifact and external credential is present and
auditable.  Missing data remain explicit blockers rather than being downgraded.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.area_weighted_weather import sha256_file
from src.ingest.credentials import credential_presence

REPORT_PATH = PROJECT_ROOT / "results" / "phase2" / "preflight" / "phase2_preflight_report.json"
FORMAL_GEOMETRY = PROJECT_ROOT / "data" / "raw" / "reference" / "cb_2024_us_county_500k.zip"
FORMAL_WEIGHTS = PROJECT_ROOT / "results" / "phase2" / "preflight" / "area_weights_ia_il_2024.json"
WEATHER_FEATURES = PROJECT_ROOT / "data" / "processed" / "phase2" / "county_year_weather_features.csv"
PHASE2_PANEL = PROJECT_ROOT / "data" / "processed" / "phase2" / "phase2_observed_panel.csv"
USDA_MANIFEST = PROJECT_ROOT / "results" / "phase2" / "data" / "usda_four_panel_manifest.json"
MISSINGNESS_EXECUTION_OVERRIDE = (
    PROJECT_ROOT / "configs" / "phase2_missingness_execution_parallel12_v0.1.yaml"
)
MAPPINGS = (
    PROJECT_ROOT / "configs" / "iowa_county_crd_v2023.csv",
    PROJECT_ROOT / "configs" / "illinois_county_asd_v2009.csv",
)
FREEZE_FILES = (
    PROJECT_ROOT / "configs" / "phase2_protocol_freeze_v0.1.yaml",
    PROJECT_ROOT / "configs" / "phase2_implementation_freeze_v0.1.yaml",
    PROJECT_ROOT / "docs" / "phase2_protocol_freeze_v0.1.md",
    PROJECT_ROOT / "docs" / "phase2_missingness_sensitivity_freeze_v0.1.md",
    MISSINGNESS_EXECUTION_OVERRIDE,
)
FORMAL_EXECUTION_FILES = (
    PROJECT_ROOT / "scripts" / "run_phase2_formal.py",
    PROJECT_ROOT / "scripts" / "phase2_formal_watchdog.py",
    PROJECT_ROOT / "src" / "orchestration" / "formal_ledger.py",
    PROJECT_ROOT / "src" / "models" / "phase2_runner.py",
    PROJECT_ROOT / "src" / "models" / "phase2_analysis.py",
)
TEXT_SUFFIXES = {".py", ".ps1", ".md", ".yaml", ".yml", ".json", ".csv", ".txt", ".toml"}
SECRET_PATTERNS = (
    re.compile(r"[A-Fa-f0-9]{8}(?:-[A-Fa-f0-9]{4}){3}-[A-Fa-f0-9]{12}"),
)
SECRET_NAME_PATTERN = re.compile(r"(?i)(?:api[_ -]?key|bearer|token|secret)")


def check(name: str, passed: bool, detail: Any, *, advisory: bool = False) -> dict[str, Any]:
    return {"name": name, "status": "PASS" if passed else "ADVISORY" if advisory else "FAIL", "detail": detail}


def _mapping_check(path: Path, expected: int) -> dict[str, Any]:
    if not path.is_file():
        return check(f"mapping:{path.name}", False, "missing")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fips = [str(row.get("county_fips") or "").zfill(5) for row in rows]
    passed = len(rows) == expected and len(set(fips)) == expected and all(value.isdigit() for value in fips)
    return check(
        f"mapping:{path.name}",
        passed,
        {"row_count": len(rows), "unique_fips": len(set(fips)), "sha256": sha256_file(path)},
    )


def _secret_scan() -> dict[str, Any]:
    findings = []
    excluded_parts = {".git", ".venv", "__pycache__", ".tmp"}
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        relative = path.relative_to(PROJECT_ROOT)
        if any(part in excluded_parts for part in relative.parts):
            continue
        if relative.parts[:2] == ("results", "phase0"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if "<REDACTED>" in line or "fake-key" in line or "example" in line.lower():
                continue
            if any(pattern.search(line) for pattern in SECRET_PATTERNS):
                findings.append({"path": str(relative), "line": number})
        if path.suffix.lower() == ".py":
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                    continue
                names = [target.id for target in targets if isinstance(target, ast.Name)]
                if (
                    any(SECRET_NAME_PATTERN.fullmatch(name) for name in names)
                    and len(value.value) >= 20
                    and ("-" in value.value or re.search(r"[A-Za-z].*\d|\d.*[A-Za-z]", value.value))
                ):
                    findings.append({"path": str(relative), "line": int(node.lineno)})
    return check("plaintext_secret_scan", not findings, {"finding_count": len(findings), "findings": findings[:20]})


def _formal_geometry_check() -> dict[str, Any]:
    detail: dict[str, Any] = {"path": str(FORMAL_GEOMETRY.relative_to(PROJECT_ROOT))}
    if not FORMAL_GEOMETRY.is_file():
        detail["reason"] = "missing official 2024 Census county ZIP"
        return check("formal_2024_county_geometry", False, detail)
    try:
        with zipfile.ZipFile(FORMAL_GEOMETRY) as archive:
            members = archive.namelist()
            required = {
                suffix: [name for name in members if name.lower().endswith(suffix)]
                for suffix in (".shp", ".shx", ".dbf", ".prj")
            }
        valid = all(len(matches) == 1 for matches in required.values())
        detail.update(
            {
                "sha256": sha256_file(FORMAL_GEOMETRY),
                "size_bytes": FORMAL_GEOMETRY.stat().st_size,
                "required_members": required,
            }
        )
    except (OSError, zipfile.BadZipFile) as exc:
        valid = False
        detail["error"] = f"{type(exc).__name__}: {exc}"
    return check("formal_2024_county_geometry", valid, detail)


def _formal_weight_check() -> dict[str, Any]:
    detail: dict[str, Any] = {"path": str(FORMAL_WEIGHTS.relative_to(PROJECT_ROOT))}
    passed = False
    if FORMAL_WEIGHTS.is_file():
        try:
            payload = json.loads(FORMAL_WEIGHTS.read_text(encoding="utf-8"))
            manifest = payload.get("manifest") or {}
            weights_path = FORMAL_WEIGHTS.parent / str(payload.get("weights_file") or "")
            expected_hash = str(manifest.get("weights_file_sha256") or "").upper()
            actual_hash = sha256_file(weights_path) if weights_path.is_file() else None
            required_arrays = {
                "county_fips",
                "x_index",
                "y_index",
                "x_center_m",
                "y_center_m",
                "intersection_area_m2",
                "normalized_weight",
            }
            with np.load(weights_path, allow_pickle=False) as matrix:
                missing_arrays = sorted(required_arrays - set(matrix.files))
                row_count = len(matrix["county_fips"]) if not missing_arrays else 0
                consistent_lengths = not missing_arrays and all(
                    len(matrix[name]) == row_count for name in required_arrays
                )
                counties = (
                    {str(value).zfill(5) for value in matrix["county_fips"].tolist()}
                    if consistent_lengths
                    else set()
                )
                finite = bool(
                    consistent_lengths
                    and np.isfinite(matrix["x_center_m"]).all()
                    and np.isfinite(matrix["y_center_m"]).all()
                    and np.isfinite(matrix["intersection_area_m2"]).all()
                    and np.isfinite(matrix["normalized_weight"]).all()
                )
            geometry = manifest.get("geometry") or {}
            internal_points = geometry.get("county_internal_points") or {}
            state_counts = geometry.get("state_counts") or {}
            passed = bool(
                manifest.get("status") == "PASS_FORMAL"
                and manifest.get("formal_phase2_eligible")
                and actual_hash == expected_hash
                and not missing_arrays
                and consistent_lengths
                and finite
                and row_count == int(manifest.get("weight_row_count", 0))
                and len(counties) == 201
                and len(internal_points) == 201
                and int(state_counts.get("17", 0)) == 102
                and int(state_counts.get("19", 0)) == 99
                and geometry.get("sha256") == sha256_file(FORMAL_GEOMETRY)
            )
            detail.update(
                {
                    "status": manifest.get("status"),
                    "county_count": len(counties),
                    "internal_point_count": len(internal_points),
                    "weight_row_count": row_count,
                    "state_counts": state_counts,
                    "formal_phase2_eligible": manifest.get("formal_phase2_eligible"),
                    "geometry_sha256": geometry.get("sha256"),
                    "weights_file_sha256": expected_hash,
                    "weights_file_actual_sha256": actual_hash,
                    "missing_arrays": missing_arrays,
                    "consistent_array_lengths": consistent_lengths,
                    "finite_numeric_arrays": finite,
                }
            )
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            detail["error"] = f"{type(exc).__name__}: {exc}"
    else:
        detail["reason"] = "missing formal 2024 area-weight manifest"
    return check("formal_area_weight_manifest", passed, detail)


def _usda_manifest_check() -> dict[str, Any]:
    detail: dict[str, Any] = {"path": str(USDA_MANIFEST.relative_to(PROJECT_ROOT))}
    if not USDA_MANIFEST.is_file():
        detail["reason"] = "live USDA state x crop x year task has not completed"
        return check("four_usda_panel_manifest", False, detail)
    try:
        manifest = json.loads(USDA_MANIFEST.read_text(encoding="utf-8"))
        panels = manifest.get("panels") or []
        identities = {(str(item.get("state")), str(item.get("crop"))) for item in panels}
        expected = {
            ("IA", "corn"),
            ("IA", "soybeans"),
            ("IL", "corn"),
            ("IL", "soybeans"),
        }
        failures = []
        panel_details = []
        if manifest.get("format") != "phase2-usda-four-panel-manifest-v2":
            failures.append("manifest_format")
        if manifest.get("panel_count") != 4 or identities != expected:
            failures.append("panel_identity")
        if manifest.get("credential_values_persisted") is not False:
            failures.append("credential_persistence_flag")
        for panel in panels:
            state = str(panel.get("state"))
            crop = str(panel.get("crop"))
            expected_counties = 99 if state == "IA" else 102 if state == "IL" else None
            raw_record = panel.get("raw_file") or {}
            raw_path = PROJECT_ROOT / str(raw_record.get("path") or "")
            audit_path = PROJECT_ROOT / str(panel.get("audit_path") or "")
            raw_ok = raw_path.is_file() and sha256_file(raw_path) == str(
                raw_record.get("sha256") or ""
            ).upper()
            audit_ok = audit_path.is_file() and sha256_file(audit_path) == str(
                panel.get("audit_sha256") or ""
            ).upper()
            audit = (
                json.loads(audit_path.read_text(encoding="utf-8"))
                if audit_ok
                else {}
            )
            panel_ok = bool(
                raw_ok
                and audit_ok
                and panel.get("years") == [2000, 2024]
                and panel.get("unit_count") == 25
                and panel.get("expected_county_count") == expected_counties
                and audit.get("audit_scope") == "full_25_year_state_crop_panel"
                and audit.get("live_gate", {}).get("status") == "PASS"
                and audit.get("county_year_contract", {}).get(
                    "structural_coverage_status"
                )
                == "PASS"
                and audit.get("credential_values_persisted") is False
            )
            if not panel_ok:
                failures.append(f"panel:{state}/{crop}")
            panel_details.append(
                {
                    "state": state,
                    "crop": crop,
                    "raw_integrity": raw_ok,
                    "audit_integrity": audit_ok,
                    "live_gate": audit.get("live_gate", {}).get("status"),
                    "completeness_status": panel.get("completeness_status"),
                    "missing_county_year_count": panel.get(
                        "missing_county_year_count"
                    ),
                    "missing_value_count": panel.get("missing_value_count"),
                }
            )
        detail.update(
            {
                "sha256": sha256_file(USDA_MANIFEST),
                "format": manifest.get("format"),
                "panel_count": len(panels),
                "panels": panel_details,
                "failures": failures,
            }
        )
        passed = not failures
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        passed = False
        detail["error"] = f"{type(exc).__name__}: {exc}"
    return check("four_usda_panel_manifest", passed, detail)


def _weather_feature_check() -> dict[str, Any]:
    manifest_path = WEATHER_FEATURES.with_suffix(".manifest.json")
    detail: dict[str, Any] = {
        "path": str(WEATHER_FEATURES.relative_to(PROJECT_ROOT)),
        "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
    }
    if not WEATHER_FEATURES.is_file() or not manifest_path.is_file():
        detail["reason"] = "completed Daymet feature CSV and manifest are both required"
        return check("complete_weather_feature_table", False, detail)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sources = manifest.get("source_artifacts") or []
        source_failures = []
        for item in sources:
            path = PROJECT_ROOT / str(item.get("path") or "")
            sidecar = path.with_suffix(".json")
            if (
                not path.is_file()
                or sha256_file(path) != str(item.get("sha256") or "").upper()
                or not sidecar.is_file()
                or sha256_file(sidecar)
                != str(item.get("sidecar_sha256") or "").upper()
            ):
                source_failures.append(
                    {"variable": item.get("variable"), "year": item.get("year")}
                )
        passed = bool(
            manifest.get("format") == "phase2-county-year-weather-features-v1"
            and manifest.get("row_count") == 201 * 25
            and manifest.get("county_count") == 201
            and manifest.get("year_min") == 2000
            and manifest.get("year_max") == 2024
            and manifest.get("output") == str(WEATHER_FEATURES.relative_to(PROJECT_ROOT))
            and manifest.get("output_sha256") == sha256_file(WEATHER_FEATURES)
            and len(sources) == 5 * 25
            and not source_failures
        )
        detail.update(
            {
                "sha256": sha256_file(WEATHER_FEATURES),
                "manifest_sha256": sha256_file(manifest_path),
                "row_count": manifest.get("row_count"),
                "county_count": manifest.get("county_count"),
                "years": [manifest.get("year_min"), manifest.get("year_max")],
                "source_artifact_count": len(sources),
                "source_integrity_failures": source_failures[:20],
            }
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        passed = False
        detail["error"] = f"{type(exc).__name__}: {exc}"
    return check("complete_weather_feature_table", passed, detail)


def _phase2_panel_check() -> dict[str, Any]:
    manifest_path = PHASE2_PANEL.with_suffix(".manifest.json")
    detail: dict[str, Any] = {
        "path": str(PHASE2_PANEL.relative_to(PROJECT_ROOT)),
        "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
    }
    if not PHASE2_PANEL.is_file() or not manifest_path.is_file():
        detail["reason"] = "persisted observed-target Phase 2 panel and manifest are required"
        return check("complete_phase2_observed_panel", False, detail)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_failures = []
        for item in manifest.get("source_artifacts") or []:
            path = PROJECT_ROOT / str(item.get("path") or "")
            if not path.is_file() or sha256_file(path) != str(item.get("sha256") or "").upper():
                source_failures.append(item.get("role"))
        frame = pd.read_csv(PHASE2_PANEL, dtype={"county_fips": str, "row_id": str})
        required_columns = {
            "row_id",
            "county_fips",
            "state_alpha",
            "crop",
            "year",
            "yield",
            "ag_district",
            "latitude",
            "longitude",
        }
        missing_columns = sorted(required_columns - set(frame.columns))
        expected_row_ids = (
            frame["state_alpha"].astype(str)
            + "_"
            + frame["crop"].astype(str)
            + "_"
            + frame["county_fips"].astype(str).str.zfill(5)
            + "_"
            + frame["year"].astype(str)
        ) if not missing_columns else pd.Series(dtype=str)
        identities = (
            set(zip(frame["state_alpha"].astype(str), frame["crop"].astype(str), strict=False))
            if not missing_columns
            else set()
        )
        expected_identities = {
            ("IA", "corn"),
            ("IA", "soybeans"),
            ("IL", "corn"),
            ("IL", "soybeans"),
        }
        source_usda = json.loads(USDA_MANIFEST.read_text(encoding="utf-8"))
        expected_group_rows = {
            f"{item['state']}/{item['crop']}": int(item["row_count"])
            for item in source_usda["panels"]
        }
        actual_group_rows = {
            f"{state}/{crop}": int(count)
            for (state, crop), count in frame.groupby(["state_alpha", "crop"], sort=True).size().items()
        } if not missing_columns else {}
        feature_columns = list(manifest.get("feature_columns") or [])
        passed = bool(
            manifest.get("format") == "phase2-observed-target-panel-v1"
            and manifest.get("output") == str(PHASE2_PANEL.relative_to(PROJECT_ROOT))
            and manifest.get("output_sha256") == sha256_file(PHASE2_PANEL)
            and manifest.get("row_count") == len(frame) == sum(expected_group_rows.values())
            and manifest.get("column_count") == len(frame.columns)
            and manifest.get("columns") == list(frame.columns)
            and manifest.get("county_count") == frame["county_fips"].nunique() == 201
            and manifest.get("year_min") == int(frame["year"].min()) == 2000
            and manifest.get("year_max") == int(frame["year"].max()) == 2024
            and manifest.get("state_crop_rows") == actual_group_rows == expected_group_rows
            and manifest.get("row_id_unique") is True
            and manifest.get("missing_cell_count") == 0
            and manifest.get("observed_targets_only") is True
            and manifest.get("target_imputation") == "prohibited"
            and not missing_columns
            and not frame.isna().any().any()
            and frame["row_id"].is_unique
            and frame["row_id"].equals(expected_row_ids)
            and identities == expected_identities
            and all(column in frame.columns for column in feature_columns)
            and np.isfinite(frame["yield"].astype(float)).all()
            and len(manifest.get("source_artifacts") or []) == 6
            and not source_failures
        )
        detail.update(
            {
                "sha256": sha256_file(PHASE2_PANEL),
                "manifest_sha256": sha256_file(manifest_path),
                "row_count": len(frame),
                "column_count": len(frame.columns),
                "county_count": int(frame["county_fips"].nunique()),
                "years": [int(frame["year"].min()), int(frame["year"].max())],
                "state_crop_rows": actual_group_rows,
                "missing_columns": missing_columns,
                "source_integrity_failures": source_failures,
            }
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        passed = False
        detail["error"] = f"{type(exc).__name__}: {exc}"
    return check("complete_phase2_observed_panel", passed, detail)


def _subprocess_check(name: str, command: list[str], timeout: int) -> dict[str, Any]:
    environment = dict(os.environ)
    environment.setdefault("LOKY_MAX_CPU_COUNT", "1")
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=timeout,
            env=environment,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return check(name, False, {"error": f"{type(exc).__name__}: {exc}"})
    return check(
        name,
        completed.returncode == 0,
        {
            "command": command,
            "exit_code": completed.returncode,
            "stdout_tail": completed.stdout[-4000:],
            "stderr_tail": completed.stderr[-4000:],
        },
    )


def run_preflight(*, run_quality_checks: bool = True) -> dict[str, Any]:
    implementation = yaml.safe_load(FREEZE_FILES[1].read_text(encoding="utf-8"))
    execution_override = (
        yaml.safe_load(MISSINGNESS_EXECUTION_OVERRIDE.read_text(encoding="utf-8"))
        if MISSINGNESS_EXECUTION_OVERRIDE.is_file()
        else {}
    )
    checks: list[dict[str, Any]] = []
    checks.append(
        check(
            "freeze_files",
            all(path.is_file() for path in FREEZE_FILES),
            {str(path.relative_to(PROJECT_ROOT)): path.is_file() for path in FREEZE_FILES},
        )
    )
    checks.append(
        check(
            "formal_execution_files",
            all(path.is_file() for path in FORMAL_EXECUTION_FILES),
            {
                str(path.relative_to(PROJECT_ROOT)): (
                    {"exists": True, "sha256": sha256_file(path)}
                    if path.is_file()
                    else {"exists": False, "sha256": None}
                )
                for path in FORMAL_EXECUTION_FILES
            },
        )
    )
    override_execution = execution_override.get("execution") or {}
    checks.append(
        check(
            "missingness_execution_override",
            execution_override.get("scope") == "phase2_missingness_sensitivity"
            and execution_override.get("parent_implementation")
            == "configs/phase2_implementation_freeze_v0.1.yaml"
            and int(override_execution.get("parallel_outer_folds", 0)) == 12
            and int(override_execution.get("parallel_model_threads_each", 0)) == 1,
            {
                "path": str(MISSINGNESS_EXECUTION_OVERRIDE.relative_to(PROJECT_ROOT)),
                "sha256": (
                    sha256_file(MISSINGNESS_EXECUTION_OVERRIDE)
                    if MISSINGNESS_EXECUTION_OVERRIDE.is_file()
                    else None
                ),
                "scope": execution_override.get("scope"),
                "parallel_outer_folds": override_execution.get("parallel_outer_folds"),
                "parallel_model_threads_each": override_execution.get(
                    "parallel_model_threads_each"
                ),
            },
        )
    )
    checks.extend((_mapping_check(MAPPINGS[0], 99), _mapping_check(MAPPINGS[1], 102)))
    checks.append(_formal_geometry_check())
    checks.append(_formal_weight_check())
    credentials = credential_presence(["USDA_NASS_API_KEY", "NASA_EARTHDATA_TOKEN"])
    checks.append(check("local_credentials", all(credentials.values()), credentials))
    checks.append(_usda_manifest_check())
    checks.append(_weather_feature_check())
    checks.append(_phase2_panel_check())
    free_disk = shutil.disk_usage(PROJECT_ROOT).free
    minimum = int(implementation["preflight"]["minimum_free_disk_bytes"])
    checks.append(check("free_disk", free_disk >= minimum, {"free_bytes": free_disk, "minimum_bytes": minimum}))
    checks.append(_secret_scan())

    advisories = []
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            import netCDF4  # noqa: F401
        except (ImportError, OSError, RuntimeError) as exc:
            checks.append(check("netcdf4_import", False, f"{type(exc).__name__}: {exc}"))
        else:
            abi = [str(item.message) for item in captured if "binary incompatibility" in str(item.message)]
            checks.append(check("netcdf4_import", True, "imported"))
            if abi:
                advisories.append({"name": "netcdf_numpy_abi_warning", "messages": abi})

    if run_quality_checks:
        python = str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe")
        ruff = str(PROJECT_ROOT / ".venv" / "Scripts" / "ruff.exe")
        checks.append(
            _subprocess_check(
                "pytest",
                [python, "-m", "pytest", "-q", "--basetemp", str(PROJECT_ROOT / ".tmp" / "pytest_preflight")],
                300,
            )
        )
        phase2_files = [
            "scripts/preflight_phase2.py",
            "scripts/phase2_task.py",
            "scripts/build_phase2_usda_manifest.py",
            "scripts/build_phase2_dataset.py",
            "scripts/build_illinois_asd_mapping.py",
            "scripts/compact_phase2_weight_manifest.py",
            "src/ingest/phase2_units.py",
            "src/features/phase2_weather.py",
            "src/features/phase2_panel.py",
            "src/features/phase2_dataset.py",
            "src/models/phase2.py",
            "src/models/phase2_runner.py",
            "src/models/phase2_analysis.py",
            "src/blocking/phase2.py",
            "src/orchestration/persistent_run.py",
            "src/orchestration/formal_ledger.py",
            "scripts/run_phase2_formal.py",
            "scripts/phase2_formal_watchdog.py",
        ]
        checks.append(_subprocess_check("ruff", [ruff, "check", *phase2_files], 120))
        checks.append(
            _subprocess_check(
                "compileall",
                [python, "-m", "compileall", "-q", "src", "scripts", "tests"],
                120,
            )
        )
    mandatory_failures = [item["name"] for item in checks if item["status"] == "FAIL"]
    ready = not mandatory_failures
    return {
        "format": "phase2-preflight-v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "ready_for_formal_phase2": ready,
        "formal_model_matrix_started": False,
        "mandatory_failures": mandatory_failures,
        "checks": checks,
        "advisories": advisories,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-quality-checks", action="store_true")
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    report = run_preflight(run_quality_checks=not args.skip_quality_checks)
    output = args.report.resolve()
    try:
        output.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise ValueError("preflight report must stay inside project root") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    if report["ready_for_formal_phase2"]:
        print("READY_FOR_FORMAL_PHASE2")
        return
    print("NOT_READY_FOR_FORMAL_PHASE2")
    print(json.dumps({"mandatory_failures": report["mandatory_failures"]}, ensure_ascii=False, indent=2))
    raise SystemExit(1)


if __name__ == "__main__":
    main()
