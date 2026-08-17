from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.phase2_task import MAPPINGS, _create_daymet, _create_usda, render_status
from src.orchestration import initialize_run

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_real_unit_factories_use_frozen_granularity() -> None:
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / ".tmp") as temporary:
        root = Path(temporary)
        with patch("scripts.phase2_task.TASK_ROOT", root):
            _create_usda("usda_one_year", 2024, 2024)
            usda = json.loads((root / "usda_one_year" / "status.json").read_text(encoding="utf-8"))
            assert len(usda["units"]) == 4
            assert {item["metadata"]["mapping"] for item in usda["units"]} == set(MAPPINGS.values())
            _create_daymet("daymet_one_year", 2024, 2024, "weights.json")
            daymet = json.loads((root / "daymet_one_year" / "status.json").read_text(encoding="utf-8"))
            assert len(daymet["units"]) == 5
            assert {item["metadata"]["variable"] for item in daymet["units"]} == {
                "prcp", "srad", "tmax", "tmin", "vp"
            }


def test_render_status_exposes_progress_logs_and_stall_advisory() -> None:
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / ".tmp") as temporary:
        root = Path(temporary)
        run_dir = root / "status_test"
        initialize_run(
            PROJECT_ROOT,
            run_dir,
            run_id="status_test",
            kind="phase2_orchestration_smoke",
            command=["smoke"],
            units=[{"unit_id": "a"}],
        )
        with patch("scripts.phase2_task.TASK_ROOT", root):
            status = render_status("status_test")
    assert status["overall_percent"] == 0.0
    assert status["logs"]["stdout"].endswith("stdout.log")
    assert status["artifact_integrity"]["status"] == "PASS"
