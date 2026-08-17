from __future__ import annotations

import json
import os
import sqlite3
from unittest.mock import patch

import pytest

from scripts.run_phase2_formal import (
    _deny_network,
    _load_missingness_execution_override,
    _offline_environment,
    _planned_worker_unit,
    _run_dir,
    _summary_staging_report,
    _validate_launch_state,
    _write_missingness_direction_comparison,
    assert_formal_run_authorized,
    run_worker,
)


def test_missingness_execution_override_freezes_twelve_single_thread_workers() -> None:
    payload = _load_missingness_execution_override()
    assert payload["scope"] == "phase2_missingness_sensitivity"
    assert payload["execution"] == {
        "parallel_outer_folds": 12,
        "parallel_model_threads_each": 1,
    }


def test_worker_payload_preserves_plan_index_and_drops_mutable_ledger_state() -> None:
    planned = _planned_worker_unit(
        {
            "unit_id": "unit_0",
            "plan_index": 17,
            "dataset": "ia_corn",
            "state": "RUNNING",
            "attempts": 1,
            "started_at": "now",
            "completed_at": None,
            "artifact": None,
            "artifact_sha256": None,
            "last_error": None,
            "progress": {"stage": "starting"},
        }
    )
    assert planned == {
        "unit_id": "unit_0",
        "plan_index": 17,
        "dataset": "ia_corn",
    }


def test_formal_run_requires_confirmation_and_ready_preflight(tmp_path) -> None:
    report = tmp_path / "preflight.json"
    report.write_text(json.dumps({"ready_for_formal_phase2": False}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="confirm-formal-run"):
        assert_formal_run_authorized(False, report)
    with pytest.raises(RuntimeError, match="not READY"):
        assert_formal_run_authorized(True, report)
    report.write_text(json.dumps({"ready_for_formal_phase2": True}), encoding="utf-8")
    assert_formal_run_authorized(True, report)


def test_formal_run_guard_rejects_started_matrix(tmp_path) -> None:
    report = tmp_path / "preflight.json"
    report.write_text(json.dumps({"ready_for_formal_phase2": True, "formal_model_matrix_started": True}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="already started"):
        assert_formal_run_authorized(True, report)


def test_run_id_is_path_safe() -> None:
    assert _run_dir("phase2_test").name == "phase2_test"
    with pytest.raises(ValueError):
        _run_dir("../escape")


def test_direct_worker_cannot_bypass_confirmation() -> None:
    with pytest.raises(RuntimeError, match="confirm-formal-run"):
        run_worker("does_not_matter")


def test_direct_worker_requires_local_only_marker(tmp_path) -> None:
    report = tmp_path / "preflight.json"
    report.write_text(
        json.dumps(
            {"ready_for_formal_phase2": True, "formal_model_matrix_started": False}
        ),
        encoding="utf-8",
    )
    with (
        patch.dict(os.environ, {}, clear=True),
        pytest.raises(RuntimeError, match="PHASE2_FORMAL_LOCAL_ONLY"),
    ):
        run_worker(
            "does_not_matter",
            confirm_formal_run=True,
            preflight_report=report,
        )


def test_formal_network_guard_rejects_tcp() -> None:
    import socket

    original_socket = socket.socket
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection
    original_marker = getattr(socket, "_phase2_formal_offline", False)
    try:
        socket._phase2_formal_offline = False
        _deny_network()
        with pytest.raises(RuntimeError, match="network access is prohibited"):
            socket.create_connection(("example.com", 443))
    finally:
        socket.socket = original_socket
        socket.socket.connect = original_connect
        socket.socket.connect_ex = original_connect_ex
        socket.create_connection = original_create_connection
        socket._phase2_formal_offline = original_marker


def test_detached_worker_environment_drops_credentials_and_proxies() -> None:
    with patch.dict(
        os.environ,
        {
            "USDA_NASS_API_KEY": "secret",
            "NASA_EARTHDATA_TOKEN": "secret",
            "HTTPS_PROXY": "http://proxy.invalid",
            "CUSTOM_PROXY": "http://proxy.invalid",
            "KEEP_ME": "yes",
        },
        clear=True,
    ):
        environment = _offline_environment()
    assert environment["PHASE2_FORMAL_LOCAL_ONLY"] == "1"
    assert environment["KEEP_ME"] == "yes"
    assert "USDA_NASS_API_KEY" not in environment
    assert "NASA_EARTHDATA_TOKEN" not in environment
    assert "HTTPS_PROXY" not in environment
    assert "CUSTOM_PROXY" not in environment


def test_resume_accepts_a_failed_launch_before_any_fold_completed() -> None:
    _validate_launch_state(
        {
            "state": "FAILED",
            "summary": {"pending": 10, "running": 0, "completed": 0, "failed": 0},
        },
        resume=True,
    )
    with pytest.raises(RuntimeError, match="prior launch attempt"):
        _validate_launch_state(
            {
                "state": "CREATED",
                "summary": {"pending": 10, "running": 0, "completed": 0, "failed": 0},
            },
            resume=True,
        )


def test_grouped_summary_path_reads_unit_id_and_streams_by_identity(tmp_path) -> None:
    database = tmp_path / "summary.sqlite3"
    fields = [
        "unit_id",
        "dataset",
        "model",
        "seed",
        "scheme",
        "row_id",
        "county_fips",
        "year",
        "yield",
        "prediction",
        "year_stratum",
        "baseline_climatology",
        "baseline_trend_extrapolation",
        "baseline_spatial_nearest_neighbor",
    ]
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE prediction (unit_id TEXT,dataset TEXT,model TEXT,seed INTEGER,"
            "scheme TEXT,row_id TEXT,county_fips TEXT,year INTEGER,yield REAL,prediction REAL,"
            "year_stratum TEXT,baseline_climatology REAL,baseline_trend_extrapolation REAL,"
            "baseline_spatial_nearest_neighbor REAL)"
        )
        rows = []
        for scheme_number, scheme in enumerate(
            ("S0_MATCHED_TO_S1", "S1", "S2", "S2_MATCHED_TO_S3", "S3")
        ):
            for county in ("19001", "19003"):
                for year in (2023, 2024):
                    truth = float(year - 1900)
                    rows.append(
                        (
                            f"unit_{scheme_number}_{year}",
                            "ia_corn",
                            "ridge",
                            11,
                            scheme,
                            f"{county}_{year}",
                            county,
                            year,
                            truth,
                            truth + scheme_number,
                            "ordinary",
                            truth + 2,
                            truth + 3,
                            truth + 4,
                        )
                    )
        connection.executemany(
            f"INSERT INTO prediction VALUES ({','.join('?' for _ in fields)})", rows
        )
    report = _summary_staging_report(database)
    assert report == {
        "identity_count": 1,
        "model_scheme_summary_rows": 5,
        "sequential_contrast_rows": 3,
        "year_strata_rows": 5,
    }


def test_missingness_direction_comparison_flags_sign_changes(tmp_path, monkeypatch) -> None:
    core_dir = tmp_path / "core"
    sensitivity_dir = tmp_path / "sensitivity"
    core_dir.mkdir()
    sensitivity_dir.mkdir()
    pd = pytest.importorskip("pandas")
    pd.DataFrame(
        [
            {
                "dataset": "ia_corn",
                "model": "ridge",
                "seed": 11,
                "contrast": "trend_contrast",
                "point_mse_difference": 1.0,
            }
        ]
    ).to_csv(core_dir / "sequential_contrasts_bootstrap.csv", index=False)
    monkeypatch.setattr(
        "scripts.run_phase2_formal._run_dir",
        lambda run_id: core_dir if run_id == "core" else sensitivity_dir,
    )
    report = _write_missingness_direction_comparison(
        sensitivity_dir,
        "core",
        pd.DataFrame(
            [
                {
                    "dataset": "ia_corn__missingness__complete_counties_within_crop_state",
                    "model": "ridge",
                    "seed": 11,
                    "contrast": "trend_contrast",
                    "point_mse_difference": -1.0,
                }
            ]
        ),
    )
    assert report["status"] == "MISSINGNESS_SENSITIVE"
    assert report["direction_conflict_count"] == 1
    assert (sensitivity_dir / "missingness_direction_comparison.csv").is_file()
