from __future__ import annotations

from unittest.mock import patch

from scripts.phase2_formal_watchdog import check_once


def test_formal_watchdog_is_read_only_by_default(tmp_path) -> None:
    status = {
        "run_id": "formal",
        "state": "FAILED",
        "process_alive": False,
        "summary": {"pending": 1, "running": 0, "completed": 0, "failed": 1, "total": 2},
    }
    with (
        patch("scripts.phase2_formal_watchdog.render_status", return_value=status),
        patch("scripts.phase2_formal_watchdog._run_dir", return_value=tmp_path),
        patch("scripts.phase2_formal_watchdog.subprocess.run") as run,
    ):
        report = check_once("formal")
    run.assert_not_called()
    assert report["attention_required"] is True
    assert report["resume_attempted"] is False
    assert (tmp_path / "logs" / "formal_watchdog_latest.json").is_file()
