"""Create, launch, resume, list, and inspect detached Phase 2 preparation tasks.

This command intentionally cannot launch the formal model matrix.  Formal model
computation belongs to a separate command protected by ``--confirm-formal-run``.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingest.phase2_units import run_daymet_unit, run_usda_unit
from src.orchestration import (
    claim_unit,
    complete_unit,
    fail_run,
    initialize_run,
    load_status,
    recover_interrupted_units,
    set_run_state,
    update_heartbeat,
    update_unit_progress,
    verify_completed_artifacts,
)

TASK_ROOT = PROJECT_ROOT / "results" / "phase2" / "tasks"
DEFAULT_WEIGHT_MANIFEST = "results/phase2/preflight/area_weights_ia_il_2024.json"
MAPPINGS = {
    "IA": "configs/iowa_county_crd_v2023.csv",
    "IL": "configs/illinois_county_asd_v2009.csv",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _run_dir(run_id: str) -> Path:
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
    if not run_id or any(character not in allowed for character in run_id):
        raise ValueError("run id may contain only letters, numbers, underscore, and hyphen")
    return TASK_ROOT / run_id


def _is_pid_running(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == 259
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def _parse_time(value: object) -> datetime | None:
    rendered = str(value or "").strip().replace("Z", "+00:00")
    if not rendered:
        return None
    try:
        parsed = datetime.fromisoformat(rendered)
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


class HeartbeatThread:
    def __init__(self, run_dir: Path, unit_id: str, interval_seconds: float) -> None:
        self.run_dir = run_dir
        self.unit_id = unit_id
        self.interval_seconds = max(float(interval_seconds), 1.0)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self.stop_event.wait(self.interval_seconds):
            with suppress(OSError, RuntimeError, ValueError):
                update_heartbeat(self.run_dir, current_unit=self.unit_id)

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.stop_event.set()
        self.thread.join(timeout=self.interval_seconds + 1.0)


def _write_smoke_unit(run_dir: Path, unit: dict[str, Any]) -> Path:
    output = run_dir / "artifacts" / f"{unit['unit_id']}.json"
    payload = {
        "unit_id": unit["unit_id"],
        "attempt": unit["attempts"],
        "metadata": unit["metadata"],
        "completed_at": datetime.now(UTC).isoformat(),
    }
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    return output


def _execute_unit(
    run_dir: Path,
    status_kind: str,
    unit: dict[str, Any],
    *,
    delay_seconds: float,
    fail_unit: str | None,
) -> Path:
    if fail_unit == unit["unit_id"] and int(unit["attempts"]) == 1:
        raise RuntimeError(f"intentional smoke failure for {fail_unit}")
    if status_kind == "phase2_orchestration_smoke":
        if delay_seconds:
            total = max(1, round(delay_seconds * 10))
            for completed in range(total):
                time.sleep(delay_seconds / total)
                update_unit_progress(
                    run_dir,
                    unit["unit_id"],
                    completed=completed + 1,
                    total=total,
                    stage="smoke_delay",
                )
        return _write_smoke_unit(run_dir, unit)
    if status_kind == "phase2_usda_ingest":
        update_unit_progress(run_dir, unit["unit_id"], completed=0, total=1, stage="requesting")
        output = run_usda_unit(PROJECT_ROOT, run_dir, unit)
        update_unit_progress(run_dir, unit["unit_id"], completed=1, total=1, stage="audited")
        return output
    if status_kind == "phase2_daymet_ingest":
        update_unit_progress(
            run_dir,
            unit["unit_id"],
            stage="loading_and_validating_weight_plan",
        )
        return run_daymet_unit(
            PROJECT_ROOT,
            run_dir,
            unit,
            progress=lambda completed, total: update_unit_progress(
                run_dir,
                unit["unit_id"],
                completed=completed,
                total=total,
                stage="range_read_and_aggregate",
                message=f"{completed}/{total} days",
            ),
        )
    raise ValueError(f"unsupported task kind: {status_kind}")


def worker(
    run_id: str,
    *,
    delay_seconds: float = 0.0,
    fail_unit: str | None = None,
    resumed: bool = False,
    heartbeat_seconds: float = 30.0,
) -> None:
    run_dir = _run_dir(run_id)
    if resumed:
        recover_interrupted_units(run_dir)
    set_run_state(run_dir, "RUNNING", resumed=resumed)
    try:
        while True:
            unit = claim_unit(run_dir)
            if unit is None:
                break
            status_kind = str(load_status(run_dir)["kind"])
            with HeartbeatThread(run_dir, unit["unit_id"], heartbeat_seconds):
                artifact = _execute_unit(
                    run_dir,
                    status_kind,
                    unit,
                    delay_seconds=delay_seconds,
                    fail_unit=fail_unit,
                )
            complete_unit(
                run_dir,
                unit["unit_id"],
                artifact=str(artifact.resolve().relative_to(PROJECT_ROOT.resolve())),
                artifact_sha256=_sha256(artifact),
            )
        set_run_state(run_dir, "COMPLETED")
    except BaseException as exc:
        fail_run(run_dir, exc)
        raise


def launch(
    run_id: str,
    *,
    delay_seconds: float,
    fail_unit: str | None,
    resumed: bool,
    heartbeat_seconds: float,
) -> int:
    run_dir = _run_dir(run_id)
    status = load_status(run_dir)
    if _is_pid_running(status.get("pid")):
        raise RuntimeError(f"task already has a live process: PID {status['pid']}")
    if resumed and status["state"] not in {"FAILED", "RUNNING", "STARTING"}:
        raise RuntimeError(f"resume requires an interrupted or failed task, got {status['state']}")
    if not resumed and status["state"] != "CREATED":
        raise RuntimeError(f"start requires a CREATED task, got {status['state']}")
    if resumed:
        verify_completed_artifacts(PROJECT_ROOT, run_dir, repair=True)
    set_run_state(run_dir, "STARTING")
    stdout_path = run_dir / "logs" / "stdout.log"
    stderr_path = run_dir / "logs" / "stderr.log"
    stdout = stdout_path.open("a", encoding="utf-8")
    stderr = stderr_path.open("a", encoding="utf-8")
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        "--run-id",
        run_id,
        "--delay-seconds",
        str(delay_seconds),
        "--heartbeat-seconds",
        str(heartbeat_seconds),
    ]
    if fail_unit:
        command.extend(["--fail-unit", fail_unit])
    if resumed:
        command.append("--resumed")
    creation_flags = 0
    process_group: dict[str, Any] = {}
    if os.name == "nt":
        creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        process_group["start_new_session"] = True
    try:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            close_fds=True,
            creationflags=creation_flags,
            **process_group,
        )
        current = load_status(run_dir)
        if current["state"] == "STARTING":
            set_run_state(run_dir, "STARTING", pid=int(process.pid))
        return int(process.pid)
    except BaseException as exc:
        fail_run(run_dir, exc)
        raise
    finally:
        stdout.close()
        stderr.close()


def render_status(run_id: str, *, stall_seconds: float = 180.0) -> dict[str, Any]:
    run_dir = _run_dir(run_id)
    status = load_status(run_dir)
    heartbeat = _parse_time(status.get("heartbeat_at"))
    heartbeat_age = (
        max(0.0, (datetime.now(UTC) - heartbeat).total_seconds()) if heartbeat else None
    )
    summary = dict(status["summary"])
    total = int(summary.get("total", 0))
    completed_equivalent = float(summary.get("completed", 0))
    current_progress = None
    if status.get("current_unit"):
        matches = [unit for unit in status["units"] if unit["unit_id"] == status["current_unit"]]
        if matches:
            current_progress = matches[0].get("progress")
            fraction = (current_progress or {}).get("fraction")
            if fraction is not None:
                completed_equivalent += float(fraction)
    fraction = completed_equivalent / total if total else 0.0
    pid_running = _is_pid_running(status.get("pid"))
    stalled = bool(
        status["state"] in {"RUNNING", "STARTING"}
        and heartbeat_age is not None
        and heartbeat_age > float(stall_seconds)
    )
    artifact_report = verify_completed_artifacts(PROJECT_ROOT, run_dir, repair=False)
    return {
        "run_id": status["run_id"],
        "kind": status["kind"],
        "state": status["state"],
        "pid": status["pid"],
        "pid_running": pid_running,
        "heartbeat_at": status["heartbeat_at"],
        "heartbeat_age_seconds": heartbeat_age,
        "stalled_advisory": stalled,
        "current_unit": status["current_unit"],
        "current_progress": current_progress,
        "overall_fraction": fraction,
        "overall_percent": round(100.0 * fraction, 2),
        "resume_count": status["resume_count"],
        "summary": summary,
        "artifact_integrity": artifact_report,
        "last_error": status["last_error"],
        "error_count": len(status.get("error_history", [])),
        "run_dir": str(run_dir),
        "logs": {
            "stdout": str(run_dir / "logs" / "stdout.log"),
            "stderr": str(run_dir / "logs" / "stderr.log"),
        },
    }


def list_runs() -> list[dict[str, Any]]:
    if not TASK_ROOT.exists():
        return []
    output = []
    for status_path in sorted(TASK_ROOT.glob("*/status.json")):
        try:
            output.append(render_status(status_path.parent.name))
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            output.append({"run_id": status_path.parent.name, "state": "UNREADABLE", "error": str(exc)})
    return output


def _create_usda(run_id: str, start_year: int, end_year: int) -> None:
    units = [
        {
            "unit_id": f"usda_{state.lower()}_{crop}_{year}",
            "state": state,
            "crop": crop,
            "year": year,
            "mapping": MAPPINGS[state],
        }
        for state in ("IA", "IL")
        for crop in ("corn", "soybeans")
        for year in range(start_year, end_year + 1)
    ]
    initialize_run(
        PROJECT_ROOT,
        _run_dir(run_id),
        run_id=run_id,
        kind="phase2_usda_ingest",
        command=["phase2_task", "worker"],
        units=units,
        metadata={"formal_model_matrix": False, "unit_contract": "state_x_crop_x_year"},
    )


def _create_daymet(run_id: str, start_year: int, end_year: int, weight_manifest: str) -> None:
    units = [
        {
            "unit_id": f"daymet_{variable}_{year}",
            "variable": variable,
            "year": year,
            "weight_manifest": weight_manifest,
            "batch_days": 16,
        }
        for variable in ("prcp", "srad", "tmax", "tmin", "vp")
        for year in range(start_year, end_year + 1)
    ]
    initialize_run(
        PROJECT_ROOT,
        _run_dir(run_id),
        run_id=run_id,
        kind="phase2_daymet_ingest",
        command=["phase2_task", "worker"],
        units=units,
        metadata={"formal_model_matrix": False, "unit_contract": "variable_x_year"},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create-smoke")
    create.add_argument("--run-id", required=True)
    create.add_argument("--units", type=int, default=3)
    for name in ("create-usda", "create-daymet"):
        command = subparsers.add_parser(name)
        command.add_argument("--run-id", required=True)
        command.add_argument("--start-year", type=int, default=2000)
        command.add_argument("--end-year", type=int, default=2024)
        if name == "create-daymet":
            command.add_argument("--weight-manifest", default=DEFAULT_WEIGHT_MANIFEST)
    for name in ("start", "resume"):
        command = subparsers.add_parser(name)
        command.add_argument("--run-id", required=True)
        command.add_argument("--delay-seconds", type=float, default=0.0)
        command.add_argument("--heartbeat-seconds", type=float, default=30.0)
        command.add_argument("--fail-unit")
    status_parser = subparsers.add_parser("status")
    status_parser.add_argument("--run-id", required=True)
    status_parser.add_argument("--stall-seconds", type=float, default=180.0)
    subparsers.add_parser("list")
    worker_parser = subparsers.add_parser("worker")
    worker_parser.add_argument("--run-id", required=True)
    worker_parser.add_argument("--delay-seconds", type=float, default=0.0)
    worker_parser.add_argument("--heartbeat-seconds", type=float, default=30.0)
    worker_parser.add_argument("--fail-unit")
    worker_parser.add_argument("--resumed", action="store_true")
    args = parser.parse_args()

    if args.command == "create-smoke":
        if args.units < 1:
            parser.error("--units must be positive")
        initialize_run(
            PROJECT_ROOT,
            _run_dir(args.run_id),
            run_id=args.run_id,
            kind="phase2_orchestration_smoke",
            command=["smoke_worker"],
            units=[{"unit_id": f"unit_{number:03d}"} for number in range(1, args.units + 1)],
            metadata={"formal_model_matrix": False},
        )
        print(json.dumps(render_status(args.run_id), ensure_ascii=False, indent=2))
    elif args.command in {"create-usda", "create-daymet"}:
        if not 2000 <= args.start_year <= args.end_year <= 2024:
            parser.error("years must satisfy 2000 <= start <= end <= 2024")
        if args.command == "create-usda":
            _create_usda(args.run_id, args.start_year, args.end_year)
        else:
            _create_daymet(args.run_id, args.start_year, args.end_year, args.weight_manifest)
        print(json.dumps(render_status(args.run_id), ensure_ascii=False, indent=2))
    elif args.command in {"start", "resume"}:
        pid = launch(
            args.run_id,
            delay_seconds=args.delay_seconds,
            fail_unit=args.fail_unit,
            resumed=args.command == "resume",
            heartbeat_seconds=args.heartbeat_seconds,
        )
        print(
            json.dumps(
                {
                    "run_id": args.run_id,
                    "launched_pid": pid,
                    "status_command": (
                        f"{sys.executable} scripts/phase2_task.py status --run-id {args.run_id}"
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "status":
        print(json.dumps(render_status(args.run_id, stall_seconds=args.stall_seconds), ensure_ascii=False, indent=2))
    elif args.command == "list":
        print(json.dumps(list_runs(), ensure_ascii=False, indent=2))
    else:
        worker(
            args.run_id,
            delay_seconds=args.delay_seconds,
            fail_unit=args.fail_unit,
            resumed=args.resumed,
            heartbeat_seconds=args.heartbeat_seconds,
        )


if __name__ == "__main__":
    main()
