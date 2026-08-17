"""Read-only watchdog for a detached Phase 2 formal model run.

The default and ``--once`` modes only inspect status and write a small local
report.  Automatic restart is intentionally disabled: a resume requires both
``--allow-resume`` and ``--confirm-formal-run`` so the watchdog cannot broaden
the formal-run authorization by itself.  This script is implemented and tested
but is not registered as a Scheduled Task by this command.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_phase2_formal import PREFLIGHT_REPORT, _run_dir, render_status

FORMAL_SCRIPT = PROJECT_ROOT / "scripts" / "run_phase2_formal.py"
DEFAULT_INTERVAL_SECONDS = 600.0


def _atomic_report(run_dir: Path, report: dict[str, Any]) -> Path:
    path = run_dir / "logs" / "formal_watchdog_latest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def check_once(
    run_id: str,
    *,
    allow_resume: bool = False,
    confirm_formal_run: bool = False,
    preflight_report: Path = PREFLIGHT_REPORT,
) -> dict[str, Any]:
    status = render_status(run_id)
    report = {
        "at": datetime.now(UTC).isoformat(),
        **status,
        "resume_attempted": False,
        "resume_authorized": bool(allow_resume and confirm_formal_run),
    }
    stale = status["state"] in {"STARTING", "RUNNING", "FAILED"} and not status[
        "process_alive"
    ]
    report["attention_required"] = bool(stale)
    if stale and allow_resume:
        if not confirm_formal_run:
            raise RuntimeError("formal watchdog resume requires --confirm-formal-run")
        command = [
            sys.executable,
            str(FORMAL_SCRIPT),
            "resume",
            "--run-id",
            run_id,
            "--confirm-formal-run",
            "--preflight-report",
            str(preflight_report.resolve()),
        ]
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        report.update(
            {
                "resume_attempted": True,
                "resume_exit_code": completed.returncode,
                "resume_stdout_tail": completed.stdout[-2000:],
                "resume_stderr_tail": completed.stderr[-2000:],
            }
        )
    report["report_path"] = str(_atomic_report(_run_dir(run_id), report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--interval-seconds", type=float, default=DEFAULT_INTERVAL_SECONDS)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--allow-resume", action="store_true")
    parser.add_argument("--confirm-formal-run", action="store_true")
    parser.add_argument("--preflight-report", type=Path, default=PREFLIGHT_REPORT)
    args = parser.parse_args()
    while True:
        report = check_once(
            args.run_id,
            allow_resume=args.allow_resume,
            confirm_formal_run=args.confirm_formal_run,
            preflight_report=args.preflight_report,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.once or report.get("state") in {"COMPLETED", "CANCELLED"}:
            return
        time.sleep(max(10.0, float(args.interval_seconds)))


if __name__ == "__main__":
    main()
