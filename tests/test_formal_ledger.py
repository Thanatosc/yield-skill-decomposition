from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from src.orchestration.formal_ledger import (
    audit_formal_ledger,
    claim_formal_unit,
    compact_formal_ledger,
    complete_formal_unit,
    fail_formal_unit,
    get_formal_unit,
    initialize_formal_run,
    load_formal_status,
    recover_formal_units,
    requeue_failed_formal_units,
    set_formal_state,
    verify_formal_artifacts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _unit(number: int) -> dict[str, object]:
    return {
        "unit_id": f"unit_{number}",
        "dataset": "ia_corn",
        "model": "ridge",
        "seed": 11,
        "scheme": "S1",
        "fold": {
            "fold_id": f"S1_year_{2000 + number}",
            "train_index": [0, 1],
            "test_index": [2],
            "metadata": {"held_out_year": 2000 + number},
        },
    }


def test_formal_ledger_is_compact_atomic_and_resumable() -> None:
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / ".tmp") as temporary:
        run_dir = Path(temporary) / "formal"
        initialize_formal_run(
            PROJECT_ROOT,
            run_dir,
            run_id="formal_test",
            kind="phase2_formal_model_matrix",
            command=["formal"],
            units=[_unit(0), _unit(1)],
            metadata={"formal_model_matrix_started": False},
        )
        status = load_formal_status(run_dir)
        assert status["summary"]["pending"] == 2
        assert "units" not in status
        assert (run_dir / "status.json").stat().st_size < 20_000
        assert (run_dir / "ledger.sqlite3").is_file()
        assert (run_dir / "plan.jsonl.gz").is_file()
        compacted = compact_formal_ledger(run_dir)
        assert compacted["state"] == "CREATED"
        assert audit_formal_ledger(run_dir)["status"] == "PASS"

        set_formal_state(run_dir, "RUNNING", pid=123, formal_started=True)
        first = claim_formal_unit(run_dir)
        assert first and first["unit_id"] == "unit_0"
        artifact = run_dir / "artifacts" / "fold_00000.json"
        artifact.write_text("ok", encoding="utf-8")
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest().upper()
        complete_formal_unit(
            run_dir,
            "unit_0",
            artifact=str(artifact.relative_to(PROJECT_ROOT)),
            artifact_sha256=digest,
        )

        second = claim_formal_unit(run_dir)
        assert second and second["unit_id"] == "unit_1"
        fail_formal_unit(run_dir, "unit_1", RuntimeError("boom"))
        assert claim_formal_unit(run_dir, max_attempts=2) is None
        queued = requeue_failed_formal_units(run_dir, max_attempts=2)
        assert queued["requeued_failed_units"] == 1
        retried = claim_formal_unit(run_dir, max_attempts=2)
        assert retried and retried["unit_id"] == "unit_1"
        assert retried["attempts"] == 2
        assert claim_formal_unit(run_dir, max_attempts=2) is None
        recover_formal_units(run_dir)
        recovered = get_formal_unit(run_dir, unit_id="unit_1")
        assert recovered["state"] == "PENDING"


def test_starting_state_does_not_record_the_launcher_pid() -> None:
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / ".tmp") as temporary:
        run_dir = Path(temporary) / "formal"
        initialize_formal_run(
            PROJECT_ROOT,
            run_dir,
            run_id="formal_starting",
            kind="phase2_formal_model_matrix",
            command=["formal"],
            units=[_unit(0)],
        )
        status = set_formal_state(run_dir, "STARTING", formal_started=True)
        assert status["pid"] is None


def test_formal_ledger_requeues_tampered_artifact() -> None:
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / ".tmp") as temporary:
        run_dir = Path(temporary) / "formal"
        initialize_formal_run(
            PROJECT_ROOT,
            run_dir,
            run_id="formal_integrity",
            kind="phase2_formal_model_matrix",
            command=["formal"],
            units=[_unit(0)],
        )
        set_formal_state(run_dir, "RUNNING")
        claimed = claim_formal_unit(run_dir)
        assert claimed
        artifact = run_dir / "artifacts" / "fold_00000.json"
        artifact.write_text("ok", encoding="utf-8")
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest().upper()
        complete_formal_unit(
            run_dir,
            "unit_0",
            artifact=str(artifact.relative_to(PROJECT_ROOT)),
            artifact_sha256=digest,
        )
        artifact.write_text("tampered", encoding="utf-8")
        report = verify_formal_artifacts(PROJECT_ROOT, run_dir, repair=True)
        assert report["status"] == "FAIL"
        assert get_formal_unit(run_dir, unit_id="unit_0")["state"] == "PENDING"
