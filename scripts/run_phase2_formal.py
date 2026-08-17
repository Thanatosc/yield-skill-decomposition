"""Detached, resumable Phase 2 formal-run orchestrator.

``plan`` is preparation only.  ``start`` and ``resume`` are deliberately
protected by an explicit confirmation flag and are never called by preflight.
The worker uses only persisted local artifacts and does not download data.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.phase2_analysis import (
    missingness_subset_manifest,
    pooled_oof_summary,
    sequential_contrast_summary,
    year_strata_summary,
)
from src.models.phase2_runner import (
    build_formal_missingness_plan,
    execute_formal_fold_unit,
    formal_model_units,
    missingness_panel_sets,
    phase2_panel_sets,
)
from src.orchestration.formal_ledger import (
    audit_formal_ledger,
    claim_formal_unit,
    compact_formal_ledger,
    complete_formal_unit,
    fail_formal_run,
    fail_formal_unit,
    heartbeat_formal,
    initialize_formal_run,
    iter_formal_units,
    load_formal_status,
    recover_formal_units,
    requeue_failed_formal_units,
    set_formal_starting_pid,
    set_formal_state,
    verify_formal_artifacts,
)

PREFLIGHT_REPORT = PROJECT_ROOT / "results" / "phase2" / "preflight" / "phase2_preflight_report.json"
PANEL = PROJECT_ROOT / "data" / "processed" / "phase2" / "phase2_observed_panel.csv"
PANEL_MANIFEST = PANEL.with_suffix(".manifest.json")
IMPLEMENTATION = PROJECT_ROOT / "configs" / "phase2_implementation_freeze_v0.1.yaml"
MISSINGNESS_EXECUTION_OVERRIDE = (
    PROJECT_ROOT / "configs" / "phase2_missingness_execution_parallel12_v0.1.yaml"
)
PROTOCOL = PROJECT_ROOT / "configs" / "phase2_protocol_freeze_v0.1.yaml"
PROTOCOL_DOC = PROJECT_ROOT / "docs" / "phase2_protocol_freeze_v0.1.md"
MISSINGNESS_FREEZE = (
    PROJECT_ROOT / "docs" / "phase2_missingness_sensitivity_freeze_v0.1.md"
)
RUN_ROOT = PROJECT_ROOT / "results" / "phase2" / "formal_runs"
SEEDS = (11, 22, 33, 44, 55)
FORMAL_SOURCE_FILES = (
    PROJECT_ROOT / "scripts" / "run_phase2_formal.py",
    PROJECT_ROOT / "src" / "orchestration" / "formal_ledger.py",
    PROJECT_ROOT / "src" / "models" / "phase2_runner.py",
    PROJECT_ROOT / "src" / "models" / "phase2.py",
    PROJECT_ROOT / "src" / "models" / "phase2_analysis.py",
    PROJECT_ROOT / "src" / "models" / "baselines.py",
    PROJECT_ROOT / "src" / "models" / "metrics.py",
    PROJECT_ROOT / "src" / "blocking" / "splitters.py",
    PROJECT_ROOT / "src" / "blocking" / "phase2.py",
    PROJECT_ROOT / "src" / "detrend" / "trend.py",
    PROTOCOL,
    PROTOCOL_DOC,
    MISSINGNESS_FREEZE,
)
_WORKER_PRIMARY: dict[str, pd.DataFrame] | None = None
_WORKER_TRANSFER: dict[str, pd.DataFrame] | None = None
_WORKER_MISSINGNESS: dict[str, pd.DataFrame] | None = None
_WORKER_FEATURE_COLUMNS: list[str] | None = None
_WORKER_IMPLEMENTATION: dict[str, Any] | None = None


def _deny_network() -> None:
    """Fail closed on TCP/UDP access while allowing local process pipes."""

    if getattr(socket, "_phase2_formal_offline", False):
        return
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def blocked_connect(instance: socket.socket, address: Any) -> Any:
        if instance.family in {socket.AF_INET, socket.AF_INET6}:
            raise RuntimeError("network access is prohibited during formal Phase 2")
        return original_connect(instance, address)

    def blocked_connect_ex(instance: socket.socket, address: Any) -> int:
        if instance.family in {socket.AF_INET, socket.AF_INET6}:
            raise RuntimeError("network access is prohibited during formal Phase 2")
        return original_connect_ex(instance, address)

    socket.socket.connect = blocked_connect
    socket.socket.connect_ex = blocked_connect_ex
    socket.create_connection = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("network access is prohibited during formal Phase 2")
    )
    socket._phase2_formal_offline = True


def _offline_environment() -> dict[str, str]:
    """Build a credential-free, proxy-free environment for the detached worker."""

    environment = dict(os.environ)
    sensitive_names = {
        "USDA_NASS_API_KEY",
        "NASA_EARTHDATA_TOKEN",
        "EARTHDATA_TOKEN",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "FTP_PROXY",
        "NO_PROXY",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
    }
    for name in list(environment):
        if name.upper() in sensitive_names or name.upper().endswith("_PROXY"):
            environment.pop(name, None)
    environment["PHASE2_FORMAL_LOCAL_ONLY"] = "1"
    return environment


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def assert_formal_run_authorized(confirm_formal_run: bool, preflight_report: Path) -> None:
    if not confirm_formal_run:
        raise RuntimeError("formal Phase 2 requires explicit --confirm-formal-run")
    if not preflight_report.is_file():
        raise RuntimeError("formal Phase 2 requires a current preflight report")
    report = json.loads(preflight_report.read_text(encoding="utf-8"))
    if not report.get("ready_for_formal_phase2"):
        raise RuntimeError("preflight report is not READY_FOR_FORMAL_PHASE2")
    if report.get("formal_model_matrix_started"):
        raise RuntimeError("preflight report claims the formal model matrix already started")


def _load_missingness_execution_override() -> dict[str, Any]:
    payload = yaml.safe_load(
        MISSINGNESS_EXECUTION_OVERRIDE.read_text(encoding="utf-8")
    )
    execution = payload.get("execution") or {}
    if payload.get("scope") != "phase2_missingness_sensitivity":
        raise RuntimeError("missingness execution override has the wrong scope")
    expected_parent = IMPLEMENTATION.relative_to(PROJECT_ROOT).as_posix()
    if payload.get("parent_implementation") != expected_parent:
        raise RuntimeError("missingness execution override has the wrong parent implementation")
    if int(execution.get("parallel_outer_folds", 0)) != 12:
        raise RuntimeError("missingness execution override must freeze 12 outer-fold workers")
    if int(execution.get("parallel_model_threads_each", 0)) != 1:
        raise RuntimeError("missingness execution override must keep each model single-threaded")
    return payload


def _assert_frozen_inputs(status: dict[str, Any], preflight_report: Path) -> None:
    metadata = status.get("metadata") or {}
    expected = {
        "panel_sha256": sha256_file(PANEL),
        "panel_manifest_sha256": sha256_file(PANEL_MANIFEST),
        "protocol_sha256": sha256_file(PROTOCOL),
        "protocol_doc_sha256": sha256_file(PROTOCOL_DOC),
        "implementation_sha256": sha256_file(IMPLEMENTATION),
        "preflight_report_sha256": sha256_file(preflight_report),
    }
    if metadata.get("matrix_role") == "missingness_sensitivity":
        execution_override = _load_missingness_execution_override()
        expected_override_path = str(
            MISSINGNESS_EXECUTION_OVERRIDE.relative_to(PROJECT_ROOT)
        )
        if metadata.get("execution_override_path") != expected_override_path:
            raise RuntimeError("missingness execution override path changed")
        expected["execution_override_sha256"] = sha256_file(
            MISSINGNESS_EXECUTION_OVERRIDE
        )
        expected_workers = int(
            execution_override["execution"]["parallel_outer_folds"]
        )
        if int(metadata.get("parallel_outer_folds", 0)) != expected_workers:
            raise RuntimeError("missingness parallel outer-fold count changed")
    mismatches = {
        name: {"planned": metadata.get(name), "current": value}
        for name, value in expected.items()
        if str(metadata.get(name) or "").upper() != value
    }
    if mismatches:
        raise RuntimeError(f"formal frozen-input integrity mismatch: {mismatches}")
    source_mismatches = {}
    planned_sources = metadata.get("source_artifacts") or {}
    for path in FORMAL_SOURCE_FILES:
        relative = str(path.relative_to(PROJECT_ROOT))
        current = sha256_file(path)
        if str(planned_sources.get(relative) or "").upper() != current:
            source_mismatches[relative] = {
                "planned": planned_sources.get(relative),
                "current": current,
            }
    if source_mismatches:
        raise RuntimeError(f"formal source integrity mismatch: {source_mismatches}")
    plan_path = PROJECT_ROOT / str(metadata.get("plan_path") or "")
    if not plan_path.is_file():
        raise RuntimeError("formal compressed plan is missing")
    if sha256_file(plan_path) != str(metadata.get("plan_compressed_sha256") or "").upper():
        raise RuntimeError("formal compressed plan checksum mismatch")
    ledger_audit = audit_formal_ledger(Path(status.get("run_dir") or plan_path.parent)) if status.get("run_dir") else audit_formal_ledger(plan_path.parent)
    if ledger_audit["status"] != "PASS":
        raise RuntimeError(f"formal ledger integrity mismatch: {ledger_audit}")
    if metadata.get("matrix_role") == "missingness_sensitivity":
        reference_run_id = str(metadata.get("reference_run_id") or "")
        if not reference_run_id:
            raise RuntimeError("missingness sensitivity has no frozen reference run")
        reference_dir = _run_dir(reference_run_id)
        reference = load_formal_status(reference_dir)
        if reference.get("kind") != "phase2_formal_model_matrix":
            raise RuntimeError("missingness reference is not the core formal matrix")
        planned_reference_sha = str(metadata.get("reference_plan_sha256") or "").upper()
        current_reference_sha = str(
            (reference.get("metadata") or {}).get("plan_sha256") or ""
        ).upper()
        if planned_reference_sha != current_reference_sha:
            raise RuntimeError("missingness reference plan checksum changed")
        if reference.get("state") != "COMPLETED":
            raise RuntimeError("missingness sensitivity requires the core formal run to complete")
        if not (reference_dir / "summary_manifest.json").is_file():
            raise RuntimeError("missingness sensitivity requires the core summary manifest")


def _assert_no_other_live_formal_run(run_id: str) -> None:
    if not RUN_ROOT.is_dir():
        return
    for candidate in RUN_ROOT.iterdir():
        if candidate.name == run_id or not (candidate / "ledger.sqlite3").is_file():
            continue
        try:
            status = load_formal_status(candidate)
        except (OSError, RuntimeError, ValueError):
            continue
        if status.get("state") in {"STARTING", "RUNNING"} and _is_pid_running(
            status.get("pid")
        ):
            raise RuntimeError(
                f"another formal Phase 2 worker is live: {candidate.name} pid={status.get('pid')}"
            )


def _run_dir(run_id: str) -> Path:
    if not run_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in run_id):
        raise ValueError("run id may contain only letters, numbers, underscore, and hyphen")
    return RUN_ROOT / run_id


def _load_inputs() -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    panel = pd.read_csv(PANEL, dtype={"county_fips": str, "row_id": str})
    implementation = yaml.safe_load(IMPLEMENTATION.read_text(encoding="utf-8"))
    manifest = json.loads(PANEL_MANIFEST.read_text(encoding="utf-8"))
    feature_columns = list(manifest.get("feature_columns") or [])
    if not feature_columns:
        raise RuntimeError("Phase 2 panel manifest has no frozen feature_columns")
    return panel, implementation, feature_columns


def create_plan(run_id: str, *, preflight_report: Path = PREFLIGHT_REPORT) -> dict[str, Any]:
    """Persist the complete unit plan without fitting a model."""

    if not preflight_report.is_file():
        raise RuntimeError("cannot plan without a preflight report")
    report = json.loads(preflight_report.read_text(encoding="utf-8"))
    if not report.get("ready_for_formal_phase2"):
        raise RuntimeError("cannot plan: preflight is not READY_FOR_FORMAL_PHASE2")
    run_dir = _run_dir(run_id)
    panel, implementation, feature_columns = _load_inputs()
    primary, transfer = phase2_panel_sets(panel)
    planned = formal_model_units(primary, seeds=SEEDS, state_transfer_panel_by_dataset=transfer)
    plan_canonical_digest = hashlib.sha256()
    for unit in planned:
        plan_canonical_digest.update(
            (json.dumps(unit, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        )
    metadata = {
        "formal_model_matrix": True,
        "formal_model_matrix_started": False,
        "plan_path": str((run_dir / "plan.jsonl.gz").relative_to(PROJECT_ROOT)),
        "plan_sha256": plan_canonical_digest.hexdigest().upper(),
        "panel_path": str(PANEL.relative_to(PROJECT_ROOT)),
        "panel_sha256": sha256_file(PANEL),
        "panel_manifest_sha256": sha256_file(PANEL_MANIFEST),
        "protocol_path": str(PROTOCOL.relative_to(PROJECT_ROOT)),
        "protocol_sha256": sha256_file(PROTOCOL),
        "protocol_doc_path": str(PROTOCOL_DOC.relative_to(PROJECT_ROOT)),
        "protocol_doc_sha256": sha256_file(PROTOCOL_DOC),
        "implementation_path": str(IMPLEMENTATION.relative_to(PROJECT_ROOT)),
        "implementation_sha256": sha256_file(IMPLEMENTATION),
        "preflight_report_sha256": sha256_file(preflight_report),
        "feature_columns": feature_columns,
        "seeds": list(SEEDS),
        "parallel_outer_folds": int(implementation["execution"]["parallel_outer_folds"]),
        "network_access": "prohibited_local_artifacts_only",
        "planned_unit_count": len(planned),
        "estimated_model_fit_count": 549400,
        "estimated_eta_hours_range": [65, 80],
        "source_artifacts": {
            str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
            for path in FORMAL_SOURCE_FILES
        },
        "created_at": datetime.now(UTC).isoformat(),
    }
    status = initialize_formal_run(
        PROJECT_ROOT,
        run_dir,
        run_id=run_id,
        kind="phase2_formal_model_matrix",
        command=[
            sys.executable,
            "scripts/run_phase2_formal.py",
            "worker",
            "--run-id",
            run_id,
            "--confirm-formal-run",
        ],
        units=planned,
        metadata=metadata,
    )
    compact_formal_ledger(run_dir)
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "planned_units": len(planned),
        **metadata,
        "status": status["state"],
    }


def _missingness_execution_mapping(
    panel: pd.DataFrame,
    subset_manifest: dict[str, Any],
) -> dict[str, Any]:
    primary, _ = phase2_panel_sets(panel)
    mappings: dict[str, Any] = {}
    execution_datasets: list[str] = []
    for dataset, primary_panel in sorted(primary.items()):
        primary_ids = frozenset(primary_panel["row_id"].astype(str))
        owners: dict[frozenset[str], dict[str, str]] = {
            primary_ids: {"kind": "core_primary", "dataset": dataset}
        }
        mappings[dataset] = {}
        for subset_name, detail in sorted(
            subset_manifest["panels"][dataset]["subsets"].items()
        ):
            row_ids = frozenset(str(value) for value in detail["row_ids"])
            owner = owners.get(row_ids)
            if owner is None:
                execution_dataset = f"{dataset}__missingness__{subset_name}"
                owner = {"kind": "missingness_run", "dataset": execution_dataset}
                owners[row_ids] = owner
                execution_datasets.append(execution_dataset)
            mappings[dataset][subset_name] = {
                **owner,
                "row_count": int(detail["row_count"]),
                "county_count": int(detail["county_count"]),
            }
    return {
        "format": "phase2-missingness-execution-map-v1",
        "unique_nonprimary_subset_panels": len(execution_datasets),
        "execution_datasets": execution_datasets,
        "mappings": mappings,
    }


def create_missingness_plan(
    run_id: str,
    *,
    reference_run_id: str,
    preflight_report: Path = PREFLIGHT_REPORT,
) -> dict[str, Any]:
    """Persist the frozen missing-target sensitivity plan without fitting models."""

    if not preflight_report.is_file():
        raise RuntimeError("cannot plan without a preflight report")
    report = json.loads(preflight_report.read_text(encoding="utf-8"))
    if not report.get("ready_for_formal_phase2"):
        raise RuntimeError("cannot plan: preflight is not READY_FOR_FORMAL_PHASE2")
    reference = load_formal_status(_run_dir(reference_run_id))
    if reference.get("kind") != "phase2_formal_model_matrix":
        raise RuntimeError("missingness sensitivity requires a core formal reference plan")
    run_dir = _run_dir(run_id)
    panel, implementation, feature_columns = _load_inputs()
    sensitivity = implementation["missingness_sensitivity_execution"]
    execution_override = _load_missingness_execution_override()
    override_execution = execution_override["execution"]
    subset_manifest = missingness_subset_manifest(panel)
    execution_mapping = _missingness_execution_mapping(panel, subset_manifest)
    planned, _ = build_formal_missingness_plan(
        panel,
        subset_manifest,
        models=list(sensitivity["models"]),
        seeds=[int(value) for value in sensitivity["seeds"]],
        schemes=list(sensitivity["schemes"]),
    )
    expected_units = int(sensitivity["planned_unit_count"])
    if len(planned) != expected_units:
        raise RuntimeError(
            f"missingness plan count changed: expected {expected_units}, observed {len(planned)}"
        )
    plan_canonical_digest = hashlib.sha256()
    for unit in planned:
        plan_canonical_digest.update(
            (json.dumps(unit, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
                "utf-8"
            )
        )
    metadata = {
        "formal_model_matrix": True,
        "formal_model_matrix_started": False,
        "matrix_role": "missingness_sensitivity",
        "reference_run_id": reference_run_id,
        "reference_plan_sha256": str(reference["metadata"]["plan_sha256"]),
        "plan_path": str((run_dir / "plan.jsonl.gz").relative_to(PROJECT_ROOT)),
        "plan_sha256": plan_canonical_digest.hexdigest().upper(),
        "panel_path": str(PANEL.relative_to(PROJECT_ROOT)),
        "panel_sha256": sha256_file(PANEL),
        "panel_manifest_sha256": sha256_file(PANEL_MANIFEST),
        "protocol_path": str(PROTOCOL.relative_to(PROJECT_ROOT)),
        "protocol_sha256": sha256_file(PROTOCOL),
        "protocol_doc_path": str(PROTOCOL_DOC.relative_to(PROJECT_ROOT)),
        "protocol_doc_sha256": sha256_file(PROTOCOL_DOC),
        "implementation_path": str(IMPLEMENTATION.relative_to(PROJECT_ROOT)),
        "implementation_sha256": sha256_file(IMPLEMENTATION),
        "execution_override_path": str(
            MISSINGNESS_EXECUTION_OVERRIDE.relative_to(PROJECT_ROOT)
        ),
        "execution_override_sha256": sha256_file(MISSINGNESS_EXECUTION_OVERRIDE),
        "preflight_report_sha256": sha256_file(preflight_report),
        "feature_columns": feature_columns,
        "models": list(sensitivity["models"]),
        "seeds": [int(value) for value in sensitivity["seeds"]],
        "schemes": list(sensitivity["schemes"]),
        "parallel_outer_folds": int(override_execution["parallel_outer_folds"]),
        "parallel_model_threads_each": int(
            override_execution["parallel_model_threads_each"]
        ),
        "network_access": "prohibited_local_artifacts_only",
        "planned_unit_count": len(planned),
        "estimated_model_fit_count": int(sensitivity["estimated_model_fit_count"]),
        "estimated_eta_hours_range": [
            int(value) for value in execution_override["estimated_eta_hours_range"]
        ],
        "missingness_execution_mapping": execution_mapping,
        "source_artifacts": {
            str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
            for path in FORMAL_SOURCE_FILES
        },
        "created_at": datetime.now(UTC).isoformat(),
    }
    status = initialize_formal_run(
        PROJECT_ROOT,
        run_dir,
        run_id=run_id,
        kind="phase2_formal_missingness_sensitivity",
        command=[
            sys.executable,
            "scripts/run_phase2_formal.py",
            "worker",
            "--run-id",
            run_id,
            "--confirm-formal-run",
        ],
        units=planned,
        metadata=metadata,
    )
    compact_formal_ledger(run_dir)
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "planned_units": len(planned),
        **metadata,
        "status": status["state"],
    }


def _initialize_fold_worker(feature_columns: list[str], implementation: dict[str, Any]) -> None:
    global _WORKER_FEATURE_COLUMNS, _WORKER_IMPLEMENTATION
    global _WORKER_MISSINGNESS, _WORKER_PRIMARY, _WORKER_TRANSFER
    _deny_network()
    full_panel = pd.read_csv(
        PANEL,
        dtype={"county_fips": str, "row_id": str},
    )
    _WORKER_PRIMARY, _WORKER_TRANSFER = phase2_panel_sets(full_panel)
    subset_manifest = missingness_subset_manifest(full_panel)
    _WORKER_MISSINGNESS = missingness_panel_sets(full_panel, subset_manifest)
    _WORKER_FEATURE_COLUMNS = list(feature_columns)
    _WORKER_IMPLEMENTATION = implementation


def _worker_fold(run_dir_string: str, unit: dict[str, Any]) -> tuple[str, str, str]:
    run_dir = Path(run_dir_string)
    if (
        _WORKER_PRIMARY is None
        or _WORKER_TRANSFER is None
        or _WORKER_MISSINGNESS is None
        or _WORKER_FEATURE_COLUMNS is None
        or _WORKER_IMPLEMENTATION is None
    ):
        raise RuntimeError("formal fold worker was not initialized")
    if unit.get("dataset_scope") == "missingness_sensitivity":
        panel = _WORKER_MISSINGNESS[unit["dataset"]]
    elif unit["scheme"] == "STATE_TRANSFER":
        panel = _WORKER_TRANSFER[unit["dataset"]]
    else:
        panel = _WORKER_PRIMARY[unit["dataset"]]
    plan_index = int(unit["plan_index"])
    output = run_dir / "artifacts" / f"fold_{plan_index:05d}.json.gz"
    if output.is_file():
        try:
            with gzip.open(output, "rt", encoding="utf-8") as stream:
                existing = json.load(stream)
            if (
                existing.get("format") == "phase2-formal-fold-v1"
                and (existing.get("unit") or {}).get("unit_id") == unit["unit_id"]
            ):
                return unit["unit_id"], str(output.relative_to(PROJECT_ROOT)), sha256_file(output)
        except (OSError, EOFError, json.JSONDecodeError, TypeError):
            pass
        quarantine = run_dir / "artifacts" / "quarantine"
        quarantine.mkdir(parents=True, exist_ok=True)
        os.replace(output, quarantine / f"{output.name}.orphan_invalid")
    result, checksum = execute_formal_fold_unit(
        panel,
        unit,
        feature_columns=_WORKER_FEATURE_COLUMNS,
        implementation=_WORKER_IMPLEMENTATION,
        output=output,
    )
    return unit["unit_id"], str(result.relative_to(PROJECT_ROOT)), checksum


def _planned_worker_unit(unit: dict[str, Any]) -> dict[str, Any]:
    """Strip mutable ledger state while preserving the immutable plan index."""

    return {
        name: value
        for name, value in unit.items()
        if name
        not in {
            "state",
            "attempts",
            "started_at",
            "completed_at",
            "artifact",
            "artifact_sha256",
            "last_error",
            "progress",
        }
    }


def _finalize_if_complete(run_dir: Path) -> None:
    status = load_formal_status(run_dir)
    summary = status["summary"]
    if int(summary["completed"]) == int(summary["total"]):
        _write_summary(run_dir)
        set_formal_state(run_dir, "COMPLETED", formal_started=True)
    elif int(summary["pending"]) == 0 and int(summary["running"]) == 0 and int(summary["failed"]):
        set_formal_state(run_dir, "FAILED", formal_started=True)


def _write_summary(run_dir: Path) -> None:
    run_status = load_formal_status(run_dir)
    metadata = run_status.get("metadata") or {}
    missingness_run = metadata.get("matrix_role") == "missingness_sensitivity"
    staging = run_dir / "summary_staging.sqlite3"
    if staging.exists():
        staging.unlink()
    metrics_path = run_dir / "fold_metrics.csv"
    predictions_path = run_dir / "oof_predictions.csv.gz"
    temporary_metrics = run_dir / ".fold_metrics.csv.tmp"
    temporary_predictions = run_dir / ".oof_predictions.csv.gz.tmp"
    fold_metric_count = 0
    prediction_count = 0
    metric_fields = [
        "unit_id",
        "dataset",
        "model",
        "seed",
        "scheme",
        "fold_id",
        "mse",
        "rmse",
        "mae",
        "r2",
        "n",
        *[
            f"baseline_{baseline}_{metric}"
            for baseline in (
                "climatology",
                "trend_extrapolation",
                "spatial_nearest_neighbor",
            )
            for metric in ("mse", "rmse", "mae", "r2", "n")
        ],
    ]
    prediction_fields = [
        "unit_id",
        "dataset",
        "model",
        "seed",
        "scheme",
        "fold_id",
        "row_id",
        "county_fips",
        "state_alpha",
        "crop",
        "year",
        "ag_district",
        "yield",
        "year_stratum",
        "prediction",
        "baseline_climatology",
        "baseline_trend_extrapolation",
        "baseline_spatial_nearest_neighbor",
    ]
    connection = sqlite3.connect(staging)
    try:
        connection.execute(
            "CREATE TABLE prediction ("
            "unit_id TEXT NOT NULL,dataset TEXT NOT NULL,model TEXT NOT NULL,seed INTEGER NOT NULL,"
            "scheme TEXT NOT NULL,fold_id TEXT NOT NULL,row_id TEXT NOT NULL,county_fips TEXT NOT NULL,"
            "state_alpha TEXT NOT NULL,crop TEXT NOT NULL,year INTEGER NOT NULL,ag_district TEXT NOT NULL,"
            "yield REAL NOT NULL,year_stratum TEXT NOT NULL,prediction REAL NOT NULL,"
            "baseline_climatology REAL NOT NULL,baseline_trend_extrapolation REAL NOT NULL,"
            "baseline_spatial_nearest_neighbor REAL NOT NULL)"
        )
        insert_sql = (
            f"INSERT INTO prediction ({','.join(prediction_fields)}) VALUES "
            f"({','.join('?' for _ in prediction_fields)})"
        )
        insert_batch: list[tuple[Any, ...]] = []
        with (
            temporary_metrics.open("w", encoding="utf-8", newline="") as metric_stream,
            gzip.open(temporary_predictions, "wt", encoding="utf-8", newline="") as prediction_stream,
        ):
            metric_writer = csv.DictWriter(metric_stream, fieldnames=metric_fields)
            prediction_writer = csv.DictWriter(prediction_stream, fieldnames=prediction_fields)
            metric_writer.writeheader()
            prediction_writer.writeheader()
            for unit in iter_formal_units(run_dir, state="COMPLETED"):
                artifact = PROJECT_ROOT / str(unit["artifact"])
                with gzip.open(artifact, "rt", encoding="utf-8") as stream:
                    payload = json.load(stream)
                record = {
                    "unit_id": unit["unit_id"],
                    "dataset": unit["dataset"],
                    "model": unit["model"],
                    "seed": unit["seed"],
                    "scheme": unit["scheme"],
                    "fold_id": unit["fold"]["fold_id"],
                    **payload.get("metrics", {}),
                }
                for baseline, baseline_metrics in payload.get("baseline_metrics", {}).items():
                    for metric, value in baseline_metrics.items():
                        record[f"baseline_{baseline}_{metric}"] = value
                metric_writer.writerow(record)
                fold_metric_count += 1
                rows = [
                    {
                        "unit_id": unit["unit_id"],
                        "dataset": unit["dataset"],
                        "model": unit["model"],
                        "seed": unit["seed"],
                        "scheme": unit["scheme"],
                        "fold_id": unit["fold"]["fold_id"],
                        **row,
                    }
                    for row in payload.get("rows", [])
                ]
                prediction_writer.writerows(rows)
                prediction_count += len(rows)
                insert_batch.extend(
                    tuple(row[field] for field in prediction_fields) for row in rows
                )
                if len(insert_batch) >= 10_000:
                    connection.executemany(insert_sql, insert_batch)
                    connection.commit()
                    insert_batch.clear()
            if insert_batch:
                connection.executemany(insert_sql, insert_batch)
                connection.commit()
        os.replace(temporary_metrics, metrics_path)
        os.replace(temporary_predictions, predictions_path)
        connection.execute(
            "CREATE INDEX idx_prediction_identity ON prediction(dataset,model,seed,scheme,row_id)"
        )
        connection.commit()
        identities = connection.execute(
            "SELECT DISTINCT dataset,model,seed FROM prediction "
            "ORDER BY dataset,model,seed"
        ).fetchall()
        summary_frames: list[pd.DataFrame] = []
        contrast_frames: list[pd.DataFrame] = []
        strata_frames: list[pd.DataFrame] = []
        for identity_number, (dataset, model, seed) in enumerate(identities):
            group = pd.read_sql_query(
                "SELECT unit_id,dataset,model,seed,scheme,row_id,county_fips,year,yield,"
                "prediction,year_stratum,baseline_climatology,baseline_trend_extrapolation,"
                "baseline_spatial_nearest_neighbor FROM prediction "
                "WHERE dataset=? AND model=? AND seed=? ORDER BY scheme,unit_id,row_id",
                connection,
                params=(dataset, model, int(seed)),
            )
            summary_frames.append(pooled_oof_summary(group))
            if not str(dataset).endswith("_state_transfer"):
                contrast_input = (
                    group.sort_values("unit_id", kind="stable")
                    .drop_duplicates(
                        ["dataset", "model", "seed", "scheme", "row_id"],
                        keep="first",
                    )
                    .reset_index(drop=True)
                )
                contrast_frames.append(
                    sequential_contrast_summary(contrast_input, replicates=2000)
                )
            strata_frames.append(
                year_strata_summary(
                    group,
                    replicates=2000,
                    seed_offset=300000 + identity_number * 100,
                )
            )
    finally:
        connection.close()
    summaries = pd.concat(summary_frames, ignore_index=True)
    contrasts = pd.concat(contrast_frames, ignore_index=True)
    strata = pd.concat(strata_frames, ignore_index=True)
    summary_outputs = {
        "model_scheme_summaries.csv": summaries,
        "sequential_contrasts_bootstrap.csv": contrasts,
        "year_strata_summaries.csv": strata,
    }
    for name, frame in summary_outputs.items():
        temporary = run_dir / f".{name}.tmp"
        frame.to_csv(temporary, index=False)
        os.replace(temporary, run_dir / name)
    panel = pd.read_csv(PANEL, dtype={"county_fips": str, "row_id": str})
    missingness = missingness_subset_manifest(panel)
    missingness_path = run_dir / "missingness_subset_manifest.json"
    temporary_missingness = run_dir / ".missingness_subset_manifest.json.tmp"
    temporary_missingness.write_text(
        json.dumps(missingness, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_missingness, missingness_path)
    direction_comparison: dict[str, Any] | None = None
    if missingness_run:
        direction_comparison = _write_missingness_direction_comparison(
            run_dir,
            str(metadata["reference_run_id"]),
            contrasts,
        )
    artifact_names = [
        "fold_metrics.csv",
        "oof_predictions.csv.gz",
        "model_scheme_summaries.csv",
        "sequential_contrasts_bootstrap.csv",
        "year_strata_summaries.csv",
        "missingness_subset_manifest.json",
    ]
    if direction_comparison is not None:
        artifact_names.append("missingness_direction_comparison.csv")
    manifest = {
        "format": "phase2-formal-summary-v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "fold_metric_rows": fold_metric_count,
        "oof_prediction_rows": prediction_count,
        "artifacts": {
            name: {"path": name, "sha256": sha256_file(run_dir / name)}
            for name in artifact_names
        },
        "year_strata_status": "COMPLETE_FOLD_LOCAL_OUTER_TRAIN_ONLY",
        "missingness_sensitivity_status": (
            "SENSITIVITY_MATRIX_COMPLETE_PENDING_PRIMARY_DIRECTION_COMPARISON"
            if missingness_run
            else "SUBSETS_AND_SEPARATE_RIDGE_XGBOOST_5_SEED_MATRIX_FROZEN"
        ),
    }
    if missingness_run:
        reference_run_id = str(metadata.get("reference_run_id") or "")
        if not reference_run_id:
            raise RuntimeError("missingness sensitivity run has no reference_run_id")
        reference_manifest = _run_dir(reference_run_id) / "summary_manifest.json"
        manifest["reference_run_id"] = reference_run_id
        manifest["reference_summary_available"] = reference_manifest.is_file()
        manifest["direction_comparison"] = direction_comparison
    temporary = run_dir / "summary_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, run_dir / "summary_manifest.json")
    staging.unlink()


def _summary_staging_report(staging: Path) -> dict[str, Any]:
    """Exercise the same grouped summary path used after a complete formal run."""

    with sqlite3.connect(staging) as connection:
        identities = connection.execute(
            "SELECT DISTINCT dataset,model,seed FROM prediction "
            "ORDER BY dataset,model,seed"
        ).fetchall()
        summary_rows = 0
        contrast_rows = 0
        strata_rows = 0
        for identity_number, (dataset, model, seed) in enumerate(identities):
            group = pd.read_sql_query(
                "SELECT unit_id,dataset,model,seed,scheme,row_id,county_fips,year,yield,"
                "prediction,year_stratum,baseline_climatology,baseline_trend_extrapolation,"
                "baseline_spatial_nearest_neighbor FROM prediction "
                "WHERE dataset=? AND model=? AND seed=? ORDER BY scheme,unit_id,row_id",
                connection,
                params=(dataset, model, int(seed)),
            )
            summary_rows += len(pooled_oof_summary(group))
            if not str(dataset).endswith("_state_transfer"):
                contrast_input = (
                    group.sort_values("unit_id", kind="stable")
                    .drop_duplicates(
                        ["dataset", "model", "seed", "scheme", "row_id"],
                        keep="first",
                    )
                    .reset_index(drop=True)
                )
                contrast_rows += len(
                    sequential_contrast_summary(contrast_input, replicates=10)
                )
            strata_rows += len(
                year_strata_summary(
                    group,
                    replicates=10,
                    seed_offset=300000 + identity_number * 100,
                )
            )
    return {
        "identity_count": len(identities),
        "model_scheme_summary_rows": summary_rows,
        "sequential_contrast_rows": contrast_rows,
        "year_strata_rows": strata_rows,
    }


def _write_missingness_direction_comparison(
    run_dir: Path,
    reference_run_id: str,
    sensitivity_contrasts: pd.DataFrame,
) -> dict[str, Any]:
    reference_path = _run_dir(reference_run_id) / "sequential_contrasts_bootstrap.csv"
    if not reference_path.is_file():
        raise RuntimeError("core sequential contrast summary is missing")
    reference = pd.read_csv(reference_path)
    sensitivity = sensitivity_contrasts.copy()
    parts = sensitivity["dataset"].str.split("__missingness__", n=1, expand=True)
    if parts.shape[1] != 2 or parts.isna().any().any():
        raise RuntimeError("missingness sensitivity dataset identifiers are malformed")
    sensitivity["source_dataset"] = parts[0]
    sensitivity["subset_name"] = parts[1]
    primary = reference[
        ["dataset", "model", "seed", "contrast", "point_mse_difference"]
    ].rename(columns={"point_mse_difference": "primary_point_mse_difference"})
    comparison = sensitivity.merge(
        primary,
        left_on=["source_dataset", "model", "seed", "contrast"],
        right_on=["dataset", "model", "seed", "contrast"],
        how="left",
        validate="many_to_one",
        suffixes=("_sensitivity", "_primary"),
    )
    if comparison["primary_point_mse_difference"].isna().any():
        raise RuntimeError("missingness comparison could not match all core contrasts")
    comparison = comparison.rename(
        columns={"point_mse_difference": "sensitivity_point_mse_difference"}
    )
    comparison["primary_direction"] = comparison[
        "primary_point_mse_difference"
    ].map(lambda value: int((value > 0) - (value < 0)))
    comparison["sensitivity_direction"] = comparison[
        "sensitivity_point_mse_difference"
    ].map(lambda value: int((value > 0) - (value < 0)))
    comparison["direction_conflict"] = (
        comparison["primary_direction"] != comparison["sensitivity_direction"]
    )
    columns = [
        "source_dataset",
        "subset_name",
        "model",
        "seed",
        "contrast",
        "primary_point_mse_difference",
        "sensitivity_point_mse_difference",
        "primary_direction",
        "sensitivity_direction",
        "direction_conflict",
    ]
    output = run_dir / "missingness_direction_comparison.csv"
    temporary = run_dir / ".missingness_direction_comparison.csv.tmp"
    comparison[columns].to_csv(temporary, index=False)
    os.replace(temporary, output)
    conflict_count = int(comparison["direction_conflict"].sum())
    return {
        "status": "MISSINGNESS_SENSITIVE" if conflict_count else "DIRECTION_STABLE",
        "comparison_rows": len(comparison),
        "direction_conflict_count": conflict_count,
        "artifact": output.name,
    }


def run_worker(
    run_id: str,
    *,
    resume: bool = False,
    confirm_formal_run: bool = False,
    preflight_report: Path = PREFLIGHT_REPORT,
) -> None:
    assert_formal_run_authorized(confirm_formal_run, preflight_report)
    if os.environ.get("PHASE2_FORMAL_LOCAL_ONLY") != "1":
        raise RuntimeError("formal worker requires PHASE2_FORMAL_LOCAL_ONLY=1")
    _deny_network()
    _assert_no_other_live_formal_run(run_id)
    run_dir = _run_dir(run_id)
    try:
        if resume:
            recover_formal_units(run_dir)
            verify_formal_artifacts(PROJECT_ROOT, run_dir, repair=True)
        status = load_formal_status(run_dir)
        _assert_frozen_inputs(status, preflight_report)
        attempt_limit = int(status.get("resume_count", 0)) + (2 if resume else 1)
        if resume:
            requeue_failed_formal_units(run_dir, max_attempts=attempt_limit)
        set_formal_state(
            run_dir,
            "RUNNING",
            pid=os.getpid(),
            resumed=resume,
            formal_started=True,
        )
        feature_columns = list(status["metadata"]["feature_columns"])
        implementation = yaml.safe_load(IMPLEMENTATION.read_text(encoding="utf-8"))
        workers = int(status["metadata"].get("parallel_outer_folds", 4))
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_fold_worker,
            initargs=(feature_columns, implementation),
        ) as pool:
            futures: dict[Any, dict[str, Any]] = {}
            while True:
                while len(futures) < workers:
                    unit = claim_formal_unit(run_dir, max_attempts=attempt_limit)
                    if unit is None:
                        break
                    planned = _planned_worker_unit(unit)
                    future = pool.submit(_worker_fold, str(run_dir), planned)
                    futures[future] = unit
                if not futures:
                    break
                done, _ = wait(tuple(futures), timeout=30.0, return_when=FIRST_COMPLETED)
                heartbeat_formal(run_dir)
                for future in done:
                    unit = futures.pop(future)
                    try:
                        unit_id, artifact, checksum = future.result()
                        complete_formal_unit(
                            run_dir,
                            unit_id,
                            artifact=artifact,
                            artifact_sha256=checksum,
                        )
                    except Exception as exc:  # noqa: BLE001 - persisted for resume
                        fail_formal_unit(run_dir, unit["unit_id"], exc)
        _finalize_if_complete(run_dir)
    except BaseException as exc:
        with suppress(Exception):
            fail_formal_run(run_dir, exc)
        raise


def render_status(run_id: str) -> dict[str, Any]:
    status = load_formal_status(_run_dir(run_id))
    summary = status.get("summary", {})
    started = status.get("started_at")
    elapsed = 0.0
    if started:
        value = datetime.fromisoformat(started).astimezone(UTC)
        elapsed = max(0.0, (datetime.now(UTC) - value).total_seconds())
    completed = int(summary.get("completed", 0))
    total = int(summary.get("total", 0))
    rate = completed / elapsed if elapsed and completed else 0.0
    eta = (total - completed) / rate if rate else None
    pid = status.get("pid")
    return {
        "run_id": run_id,
        "state": status.get("state"),
        "pid": pid,
        "process_alive": _is_pid_running(pid),
        "host": status.get("host"),
        "heartbeat_at": status.get("heartbeat_at"),
        "current_unit": status.get("current_unit"),
        "active_units": status.get("active_units", []),
        "formal_model_matrix_started": bool(
            status.get("metadata", {}).get("formal_model_matrix_started")
        ),
        "summary": summary,
        "elapsed_seconds": round(elapsed, 1),
        "eta_seconds": round(eta, 1) if eta is not None else None,
        "run_dir": str(_run_dir(run_id)),
    }


def list_runs() -> list[dict[str, Any]]:
    if not RUN_ROOT.is_dir():
        return []
    result = []
    for path in sorted(RUN_ROOT.iterdir()):
        if path.is_dir() and (path / "status.json").is_file():
            result.append(render_status(path.name))
    return result


def _validate_launch_state(existing: dict[str, Any], *, resume: bool) -> None:
    summary = existing.get("summary") or {}
    completed = int(summary.get("completed", 0))
    failed = int(summary.get("failed", 0))
    running = int(summary.get("running", 0))
    if resume:
        if existing.get("state") == "COMPLETED":
            raise RuntimeError("completed formal run cannot be resumed")
        if existing.get("state") == "CREATED" and not (completed or failed or running):
            raise RuntimeError("resume requires a prior launch attempt")
        return
    if existing.get("state") != "CREATED" or completed or failed or running:
        raise RuntimeError("start is valid only for a pristine CREATED formal plan; use resume")


def _launch(run_id: str, *, resume: bool, confirm_formal_run: bool, preflight_report: Path) -> dict[str, Any]:
    assert_formal_run_authorized(confirm_formal_run, preflight_report)
    run_dir = _run_dir(run_id)
    if not (run_dir / "status.json").is_file():
        raise RuntimeError("formal run must be planned first")
    existing = load_formal_status(run_dir)
    _assert_frozen_inputs(existing, preflight_report)
    _assert_no_other_live_formal_run(run_id)
    if existing.get("state") in {"STARTING", "RUNNING"} and _is_pid_running(existing.get("pid")):
        raise RuntimeError(f"formal run already has a live worker: pid={existing.get('pid')}")
    _validate_launch_state(existing, resume=resume)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        "--run-id",
        run_id,
        "--confirm-formal-run",
        "--preflight-report",
        str(preflight_report.resolve()),
    ]
    if resume:
        command.append("--resume")
    set_formal_state(
        run_dir,
        "STARTING",
        formal_started=True,
    )
    environment = _offline_environment()
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    log_path = run_dir / "logs" / "worker.log"
    log = log_path.open("ab", buffering=0)
    try:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            close_fds=True,
        )
    except BaseException as exc:
        log.close()
        with suppress(Exception):
            fail_formal_run(run_dir, exc)
        raise
    try:
        set_formal_starting_pid(run_dir, process.pid)
    except Exception:
        with suppress(OSError):
            process.terminate()
        with suppress(Exception):
            fail_formal_run(run_dir, "detached launch state transition failed")
        raise
    log.close()
    return {
        "run_id": run_id,
        "launched_pid": process.pid,
        "command": command,
        "network_access": "prohibited_local_artifacts_only",
        "log_path": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("plan", "plan-missingness", "status", "list", "start", "resume", "worker"),
    )
    parser.add_argument("--run-id")
    parser.add_argument("--reference-run-id")
    parser.add_argument("--confirm-formal-run", action="store_true")
    parser.add_argument("--preflight-report", type=Path, default=PREFLIGHT_REPORT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        if not args.run_id:
            parser.error("plan requires --run-id")
        output = create_plan(args.run_id, preflight_report=args.preflight_report)
    elif args.command == "plan-missingness":
        if not args.run_id or not args.reference_run_id:
            parser.error("plan-missingness requires --run-id and --reference-run-id")
        output = create_missingness_plan(
            args.run_id,
            reference_run_id=args.reference_run_id,
            preflight_report=args.preflight_report,
        )
    elif args.command == "status":
        if not args.run_id:
            parser.error("status requires --run-id")
        output = render_status(args.run_id)
    elif args.command == "list":
        output = list_runs()
    elif args.command in {"start", "resume"}:
        if not args.run_id:
            parser.error(f"{args.command} requires --run-id")
        output = _launch(args.run_id, resume=args.command == "resume", confirm_formal_run=args.confirm_formal_run, preflight_report=args.preflight_report)
    else:
        if not args.run_id:
            parser.error("worker requires --run-id")
        run_worker(
            args.run_id,
            resume=args.resume,
            confirm_formal_run=args.confirm_formal_run,
            preflight_report=args.preflight_report,
        )
        return
    print(json.dumps(output, ensure_ascii=False, indent=2))


def _is_pid_running(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            return bool(ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))) and int(exit_code.value) == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


if __name__ == "__main__":
    main()
