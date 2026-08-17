"""Atomic on-disk state for detached, resumable experiment processes."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class PersistentRunError(RuntimeError):
    """Raised when a persistent run state transition is invalid."""


TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED"}
UNIT_STATES = {"PENDING", "RUNNING", "COMPLETED", "FAILED"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _inside_root(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise PersistentRunError(f"run path must stay inside project root: {resolved}") from exc
    return resolved


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_status(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "status.json"
    if not path.exists():
        raise FileNotFoundError(f"missing run status: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PersistentRunError("status.json must contain an object")
    return payload


def _summary(status: Mapping[str, Any]) -> dict[str, int]:
    counts = {state.lower(): 0 for state in UNIT_STATES}
    for unit in status["units"]:
        counts[str(unit["state"]).lower()] += 1
    counts["total"] = len(status["units"])
    return counts


def _save(run_dir: Path, status: dict[str, Any]) -> dict[str, Any]:
    status["updated_at"] = utc_now()
    status["summary"] = _summary(status)
    _atomic_json(run_dir / "status.json", status)
    return status


@contextmanager
def _claim_lock(run_dir: Path):
    """Serialize cross-process claims with a recoverable lock marker."""

    lock = run_dir / ".claim.lock"
    deadline = time.monotonic() + 30.0
    descriptor: int | None = None
    while descriptor is None:
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 3600:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() >= deadline:
                raise PersistentRunError(f"timed out waiting for claim lock: {run_dir}")
            time.sleep(0.05)
    try:
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        yield
    finally:
        os.close(descriptor)
        with suppress(FileNotFoundError):
            lock.unlink()


def _unit(status: Mapping[str, Any], unit_id: str) -> dict[str, Any]:
    matches = [unit for unit in status["units"] if unit["unit_id"] == unit_id]
    if len(matches) != 1:
        raise PersistentRunError(f"unit_id is not unique: {unit_id}")
    return matches[0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _artifact_path(project_root: Path, artifact: object) -> Path:
    rendered = str(artifact or "").strip()
    if not rendered:
        raise PersistentRunError("completed unit has no artifact path")
    candidate = Path(rendered)
    resolved = candidate.resolve() if candidate.is_absolute() else (project_root / candidate).resolve()
    return _inside_root(resolved, project_root)


def verify_completed_artifacts(
    project_root: Path,
    run_dir: Path,
    *,
    repair: bool = False,
) -> dict[str, Any]:
    """Verify every completed artifact before resume; optionally requeue invalid units."""

    status = load_status(run_dir)
    checked = 0
    invalid: list[dict[str, Any]] = []
    for unit in status["units"]:
        if unit["state"] != "COMPLETED":
            continue
        checked += 1
        reasons: list[str] = []
        try:
            artifact_path = _artifact_path(project_root, unit.get("artifact"))
        except PersistentRunError as exc:
            artifact_path = None
            reasons.append(str(exc))
        if artifact_path is not None:
            if not artifact_path.is_file():
                reasons.append("artifact_missing")
            else:
                expected = str(unit.get("artifact_sha256") or "").upper()
                if not expected:
                    reasons.append("artifact_checksum_missing")
                elif sha256_file(artifact_path) != expected:
                    reasons.append("artifact_checksum_mismatch")
        if reasons:
            invalid.append({"unit_id": unit["unit_id"], "reasons": reasons})
            if repair:
                unit.update(
                    {
                        "state": "PENDING",
                        "started_at": None,
                        "completed_at": None,
                        "artifact": None,
                        "artifact_sha256": None,
                        "last_error": "artifact_revalidation_failed: " + ",".join(reasons),
                    }
                )
                unit.setdefault("progress", {}).update(
                    {
                        "completed": 0,
                        "fraction": 0.0 if unit.get("progress", {}).get("total") else None,
                        "stage": "pending_rebuild",
                        "message": "artifact_revalidation_failed",
                        "updated_at": utc_now(),
                    }
                )
    if repair and invalid:
        _save(run_dir, status)
    return {
        "status": "PASS" if not invalid else "FAIL",
        "checked_completed_units": checked,
        "invalid_count": len(invalid),
        "invalid": invalid,
        "repaired": bool(repair and invalid),
    }


def initialize_run(
    project_root: Path,
    run_dir: Path,
    *,
    run_id: str,
    kind: str,
    command: Sequence[str],
    units: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    target = _inside_root(run_dir, project_root)
    if target.exists():
        raise FileExistsError(f"run directory already exists: {target}")
    unit_rows = []
    seen: set[str] = set()
    for raw in units:
        unit_id = str(raw.get("unit_id") or "").strip()
        if not unit_id or unit_id in seen:
            raise PersistentRunError(f"unit_id must be unique and non-empty: {unit_id!r}")
        seen.add(unit_id)
        unit_rows.append(
            {
                "unit_id": unit_id,
                "state": "PENDING",
                "attempts": 0,
                "started_at": None,
                "completed_at": None,
                "artifact": None,
                "artifact_sha256": None,
                "last_error": None,
                "progress": {
                    "completed": 0,
                    "total": None,
                    "fraction": None,
                    "stage": None,
                    "message": None,
                    "updated_at": None,
                },
                "metadata": {str(key): value for key, value in raw.items() if key != "unit_id"},
            }
        )
    if not unit_rows:
        raise PersistentRunError("a run must contain at least one work unit")
    target.mkdir(parents=True)
    for name in ("checkpoints", "logs", "artifacts"):
        (target / name).mkdir()
    now = utc_now()
    status = {
        "format": "yield-skill-persistent-run-v1",
        "run_id": run_id,
        "kind": kind,
        "state": "CREATED",
        "created_at": now,
        "updated_at": now,
        "started_at": None,
        "completed_at": None,
        "pid": None,
        "host": socket.gethostname(),
        "command": list(command),
        "resume_count": 0,
        "heartbeat_at": None,
        "current_unit": None,
        "last_error": None,
        "error_history": [],
        "metadata": dict(metadata or {}),
        "units": unit_rows,
    }
    return _save(target, status)


def set_run_state(
    run_dir: Path,
    state: str,
    *,
    pid: int | None = None,
    resumed: bool = False,
) -> dict[str, Any]:
    status = load_status(run_dir)
    if status["state"] in TERMINAL_STATES and state not in {"STARTING", "RUNNING"}:
        raise PersistentRunError(f"run is already terminal: {status['state']}")
    if state not in {"CREATED", "STARTING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"}:
        raise PersistentRunError(f"unknown run state: {state}")
    status["state"] = state
    if state == "STARTING":
        status["pid"] = int(pid) if pid is not None else None
        status["heartbeat_at"] = utc_now()
    elif state == "RUNNING":
        status["started_at"] = status["started_at"] or utc_now()
        status["completed_at"] = None
        status["pid"] = int(pid if pid is not None else os.getpid())
        status["heartbeat_at"] = utc_now()
        status["last_error"] = None
        if resumed:
            status["resume_count"] = int(status["resume_count"]) + 1
    elif state in TERMINAL_STATES:
        status["completed_at"] = utc_now()
        status["pid"] = None
        status["current_unit"] = None
        if state == "COMPLETED":
            status["last_error"] = None
            status["heartbeat_at"] = utc_now()
    return _save(run_dir, status)


def recover_interrupted_units(run_dir: Path) -> dict[str, Any]:
    status = load_status(run_dir)
    for unit in status["units"]:
        if unit["state"] == "RUNNING":
            unit["state"] = "PENDING"
            unit["last_error"] = "recovered_from_interrupted_process"
            unit["started_at"] = None
            unit.setdefault("progress", {})["message"] = "recovered_from_interrupted_process"
            unit["progress"]["updated_at"] = utc_now()
    status["current_unit"] = None
    return _save(run_dir, status)


def claim_unit(run_dir: Path, *, max_attempts: int | None = None) -> dict[str, Any] | None:
    with _claim_lock(run_dir):
        status = load_status(run_dir)
        if status["state"] != "RUNNING":
            raise PersistentRunError("cannot claim work unless the run is RUNNING")
        for unit in status["units"]:
            if unit["state"] in {"PENDING", "FAILED"} and (
                max_attempts is None or int(unit["attempts"]) < int(max_attempts)
            ):
                unit["state"] = "RUNNING"
                unit["attempts"] = int(unit["attempts"]) + 1
                unit["started_at"] = utc_now()
                unit["completed_at"] = None
                unit["last_error"] = None
                unit.setdefault("progress", {}).update(
                    {
                        "completed": 0,
                        "total": unit.get("progress", {}).get("total"),
                        "fraction": 0.0 if unit.get("progress", {}).get("total") else None,
                        "stage": "starting",
                        "message": None,
                        "updated_at": utc_now(),
                    }
                )
                status["current_unit"] = unit["unit_id"]
                status["heartbeat_at"] = utc_now()
                _save(run_dir, status)
                return dict(unit)
        return None


def complete_unit(
    run_dir: Path,
    unit_id: str,
    *,
    artifact: str,
    artifact_sha256: str,
) -> dict[str, Any]:
    status = load_status(run_dir)
    matches = [unit for unit in status["units"] if unit["unit_id"] == unit_id]
    if len(matches) != 1 or matches[0]["state"] != "RUNNING":
        raise PersistentRunError(f"unit is not uniquely RUNNING: {unit_id}")
    unit = matches[0]
    unit.update(
        {
            "state": "COMPLETED",
            "completed_at": utc_now(),
            "artifact": artifact,
            "artifact_sha256": artifact_sha256,
            "last_error": None,
        }
    )
    progress = unit.setdefault("progress", {})
    total = progress.get("total")
    progress.update(
        {
            "completed": total if total is not None else progress.get("completed", 0),
            "fraction": 1.0,
            "stage": "completed",
            "message": None,
            "updated_at": utc_now(),
        }
    )
    status["current_unit"] = None
    status["heartbeat_at"] = utc_now()
    return _save(run_dir, status)


def fail_unit(run_dir: Path, unit_id: str, error: BaseException | str) -> dict[str, Any]:
    """Persist a retryable unit failure without terminating the whole run."""

    status = load_status(run_dir)
    unit = _unit(status, unit_id)
    if unit["state"] != "RUNNING":
        raise PersistentRunError(f"unit is not RUNNING: {unit_id}")
    rendered = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
    unit.update({"state": "FAILED", "completed_at": utc_now(), "last_error": rendered[:4000]})
    unit.setdefault("progress", {}).update(
        {"stage": "failed", "message": rendered[:1000], "updated_at": utc_now()}
    )
    status.setdefault("error_history", []).append(
        {"at": utc_now(), "unit_id": unit_id, "error": rendered[:4000]}
    )
    status["current_unit"] = None
    status["heartbeat_at"] = utc_now()
    return _save(run_dir, status)


def update_heartbeat(run_dir: Path, *, current_unit: str | None = None) -> dict[str, Any]:
    status = load_status(run_dir)
    if status["state"] != "RUNNING":
        raise PersistentRunError("heartbeat is only valid for a RUNNING task")
    status["heartbeat_at"] = utc_now()
    if current_unit is not None:
        status["current_unit"] = current_unit
    return _save(run_dir, status)


def update_unit_progress(
    run_dir: Path,
    unit_id: str,
    *,
    completed: float | None = None,
    total: float | None = None,
    stage: str | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    """Atomically persist progress for a long-running work unit and heartbeat."""

    status = load_status(run_dir)
    if status["state"] != "RUNNING":
        raise PersistentRunError("unit progress is only valid for a RUNNING task")
    unit = _unit(status, unit_id)
    if unit["state"] != "RUNNING":
        raise PersistentRunError(f"unit is not RUNNING: {unit_id}")
    progress = unit.setdefault("progress", {})
    if total is not None:
        if float(total) <= 0:
            raise PersistentRunError("progress total must be positive")
        progress["total"] = total
    if completed is not None:
        if float(completed) < 0:
            raise PersistentRunError("progress completed must be non-negative")
        progress["completed"] = completed
    progress_total = progress.get("total")
    progress_completed = progress.get("completed")
    if progress_total is not None and progress_completed is not None:
        if float(progress_completed) > float(progress_total):
            raise PersistentRunError("progress completed cannot exceed total")
        progress["fraction"] = float(progress_completed) / float(progress_total)
    if stage is not None:
        progress["stage"] = str(stage)
    if message is not None:
        progress["message"] = str(message)[:1000]
    now = utc_now()
    progress["updated_at"] = now
    status["heartbeat_at"] = now
    status["current_unit"] = unit_id
    return _save(run_dir, status)


def fail_run(run_dir: Path, error: BaseException) -> dict[str, Any]:
    status = load_status(run_dir)
    current = status.get("current_unit")
    if current:
        for unit in status["units"]:
            if unit["unit_id"] == current and unit["state"] == "RUNNING":
                unit["state"] = "FAILED"
                unit["last_error"] = f"{type(error).__name__}: {error}"
                unit["completed_at"] = utc_now()
                unit.setdefault("progress", {}).update(
                    {
                        "stage": "failed",
                        "message": f"{type(error).__name__}: {error}"[:1000],
                        "updated_at": utc_now(),
                    }
                )
    status["state"] = "FAILED"
    status["completed_at"] = utc_now()
    status["pid"] = None
    status["current_unit"] = None
    rendered_error = f"{type(error).__name__}: {error}"
    status["last_error"] = rendered_error
    status.setdefault("error_history", []).append(
        {"at": utc_now(), "unit_id": current, "error": rendered_error}
    )
    return _save(run_dir, status)
