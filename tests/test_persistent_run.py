from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from src.orchestration import (
    claim_unit,
    complete_unit,
    fail_run,
    initialize_run,
    load_status,
    recover_interrupted_units,
    set_run_state,
    update_unit_progress,
    verify_completed_artifacts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = PROJECT_ROOT / ".tmp"


def test_completed_units_survive_failure_and_resume() -> None:
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        run_dir = Path(temporary) / "run"
        initialize_run(
            PROJECT_ROOT,
            run_dir,
            run_id="resume_test",
            kind="unit_test",
            command=["test"],
            units=[{"unit_id": "a"}, {"unit_id": "b"}],
        )
        set_run_state(run_dir, "RUNNING")
        first = claim_unit(run_dir)
        assert first and first["unit_id"] == "a"
        complete_unit(run_dir, "a", artifact="a.json", artifact_sha256="ABC")
        second = claim_unit(run_dir)
        assert second and second["unit_id"] == "b"
        fail_run(run_dir, RuntimeError("boom"))

        recover_interrupted_units(run_dir)
        set_run_state(run_dir, "RUNNING", resumed=True)
        resumed = claim_unit(run_dir)
        assert resumed and resumed["unit_id"] == "b"
        assert int(resumed["attempts"]) == 2
        complete_unit(run_dir, "b", artifact="b.json", artifact_sha256="DEF")
        set_run_state(run_dir, "COMPLETED")

        status = load_status(run_dir)
        assert status["state"] == "COMPLETED"
        assert status["resume_count"] == 1
        assert status["summary"]["completed"] == 2
        assert status["units"][0]["attempts"] == 1
        assert status["last_error"] is None
        assert len(status["error_history"]) == 1


def test_status_json_is_always_valid_after_atomic_transitions() -> None:
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        run_dir = Path(temporary) / "run"
        initialize_run(
            PROJECT_ROOT,
            run_dir,
            run_id="atomic_test",
            kind="unit_test",
            command=["test"],
            units=[{"unit_id": "only"}],
        )
        set_run_state(run_dir, "RUNNING")
        unit = claim_unit(run_dir)
        assert unit
        artifact = run_dir / "artifacts" / "only.txt"
        artifact.write_text("ok", encoding="utf-8")
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest().upper()
        complete_unit(run_dir, "only", artifact=str(artifact), artifact_sha256=digest)
        status = load_status(run_dir)
        assert status["summary"]["completed"] == 1
        assert not list(run_dir.glob(".status.json.*.tmp"))


def test_long_unit_progress_is_persisted_with_heartbeat() -> None:
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        run_dir = Path(temporary) / "run"
        initialize_run(
            PROJECT_ROOT,
            run_dir,
            run_id="progress_test",
            kind="unit_test",
            command=["test"],
            units=[{"unit_id": "long"}],
        )
        set_run_state(run_dir, "RUNNING")
        unit = claim_unit(run_dir)
        assert unit
        update_unit_progress(
            run_dir,
            "long",
            completed=25,
            total=100,
            stage="downloading",
            message="chunk 1",
        )
        status = load_status(run_dir)
        progress = status["units"][0]["progress"]
        assert progress["fraction"] == 0.25
        assert progress["stage"] == "downloading"
        assert status["current_unit"] == "long"
        assert status["heartbeat_at"] == progress["updated_at"]


def test_resume_requeues_completed_unit_when_artifact_is_tampered() -> None:
    with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as temporary:
        run_dir = Path(temporary) / "run"
        initialize_run(
            PROJECT_ROOT,
            run_dir,
            run_id="tamper_test",
            kind="unit_test",
            command=["test"],
            units=[{"unit_id": "only"}],
        )
        set_run_state(run_dir, "RUNNING")
        unit = claim_unit(run_dir)
        assert unit
        artifact = run_dir / "artifacts" / "only.txt"
        artifact.write_text("ok", encoding="utf-8")
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest().upper()
        complete_unit(
            run_dir,
            "only",
            artifact=str(artifact.relative_to(PROJECT_ROOT)),
            artifact_sha256=digest,
        )
        artifact.write_text("tampered", encoding="utf-8")
        report = verify_completed_artifacts(PROJECT_ROOT, run_dir, repair=True)
        status = load_status(run_dir)
        assert report["status"] == "FAIL"
        assert report["repaired"] is True
        assert status["units"][0]["state"] == "PENDING"
        assert status["units"][0]["artifact"] is None
