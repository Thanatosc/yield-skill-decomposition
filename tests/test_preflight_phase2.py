from __future__ import annotations

from pathlib import Path

import scripts.preflight_phase2 as preflight


def test_preflight_fails_closed_on_remaining_inputs_and_never_starts_matrix(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(preflight, "WEATHER_FEATURES", tmp_path / "missing_weather.csv")
    monkeypatch.setattr(preflight, "PHASE2_PANEL", tmp_path / "missing_panel.csv")
    report = preflight.run_preflight(run_quality_checks=False)
    assert report["formal_model_matrix_started"] is False
    assert all(path.is_file() for path in preflight.FORMAL_EXECUTION_FILES)
    assert next(
        item for item in report["checks"] if item["name"] == "formal_execution_files"
    )["status"] == "PASS"
    assert report["ready_for_formal_phase2"] is False
    assert "complete_weather_feature_table" in report["mandatory_failures"]
    assert "complete_phase2_observed_panel" in report["mandatory_failures"]
