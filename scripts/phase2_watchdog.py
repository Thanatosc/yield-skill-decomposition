"""Detached ten-minute watchdog for a persistent Phase 2 preparation task.

The watchdog is deliberately limited to ``phase2_task.py`` preparation runs.
It never invokes the formal Phase 2 model matrix.  When an authorized task is
failed or its worker has exited, it resumes the same run so completed artifacts
remain the checkpoint.  Only status summaries are written to the watchdog log;
credential values are never read or rendered here.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK_SCRIPT = PROJECT_ROOT / "scripts" / "phase2_task.py"
DEFAULT_INTERVAL_SECONDS = 600.0
PROXY_VARIABLES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
TASK_PROXY_VARIABLE = "PHASE2_EARTHDATA_PROXY"
REPORT_TIMEZONE = ZoneInfo("Asia/Shanghai")


def _run_dir(run_id: str) -> Path:
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
    if not run_id or any(character not in allowed for character in run_id):
        raise ValueError("run id may contain only letters, numbers, underscore, and hyphen")
    return PROJECT_ROOT / "results" / "phase2" / "tasks" / run_id


def _environment(proxy: str | None) -> dict[str, str]:
    """Return a child environment with an explicit, task-local proxy policy."""

    environment = os.environ.copy()
    if proxy is None:
        environment.pop(TASK_PROXY_VARIABLE, None)
        return environment
    for name in PROXY_VARIABLES:
        if proxy:
            environment[name] = proxy
        else:
            environment.pop(name, None)
    environment[TASK_PROXY_VARIABLE] = proxy
    return environment


def _append_log(path: Path, event: str, **fields: Any) -> None:
    record: dict[str, Any] = {
        "at": datetime.now(UTC).isoformat(),
        "event": event,
        **fields,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _invoke(run_id: str, action: str, environment: dict[str, str]) -> tuple[int, dict[str, Any] | None]:
    completed = subprocess.run(
        [sys.executable, str(TASK_SCRIPT), action, "--run-id", run_id, "--heartbeat-seconds", "10"],
        cwd=PROJECT_ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    try:
        payload = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError):
        payload = None
    return completed.returncode, payload


def _status(run_id: str, environment: dict[str, str]) -> tuple[int, dict[str, Any] | None]:
    completed = subprocess.run(
        [
            sys.executable,
            str(TASK_SCRIPT),
            "status",
            "--run-id",
            run_id,
            "--stall-seconds",
            "900",
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    try:
        payload = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError):
        payload = None
    return completed.returncode, payload


def _summary(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {"state": "UNREADABLE"}
    progress = payload.get("current_progress") or {}
    return {
        "state": payload.get("state"),
        "overall_percent": payload.get("overall_percent"),
        "current_unit": payload.get("current_unit"),
        "current_day": progress.get("completed"),
        "current_total_days": progress.get("total"),
        "heartbeat_age_seconds": payload.get("heartbeat_age_seconds"),
        "pid_running": payload.get("pid_running"),
        "summary": payload.get("summary"),
        "last_error": str(payload.get("last_error") or "")[:400],
    }


def _parse_timestamp(value: object) -> datetime | None:
    rendered = str(value or "").strip().replace("Z", "+00:00")
    if not rendered:
        return None
    try:
        parsed = datetime.fromisoformat(rendered)
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _eta_report(run_id: str, payload: dict[str, Any] | None) -> dict[str, Any]:
    """Estimate remaining time from completed unit durations, conservatively."""

    if not payload:
        return {
            "eta_status": "UNAVAILABLE",
            "eta_seconds": None,
            "eta_low_seconds": None,
            "eta_high_seconds": None,
        }
    status_path = _run_dir(run_id) / "status.json"
    try:
        raw = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, json.JSONDecodeError):
        return {
            "eta_status": "UNAVAILABLE",
            "eta_seconds": None,
            "eta_low_seconds": None,
            "eta_high_seconds": None,
        }
    durations: list[float] = []
    for unit in raw.get("units", []):
        if unit.get("state") != "COMPLETED":
            continue
        started = _parse_timestamp(unit.get("started_at"))
        finished = _parse_timestamp(unit.get("completed_at"))
        if started and finished and finished >= started:
            durations.append((finished - started).total_seconds())
    summary = payload.get("summary") or {}
    total = int(summary.get("total") or 0)
    completed = int(summary.get("completed") or 0)
    remaining_units = max(0, total - completed)
    current_progress = payload.get("current_progress") or {}
    current_fraction = current_progress.get("fraction")
    try:
        current_fraction = min(1.0, max(0.0, float(current_fraction)))
    except (TypeError, ValueError):
        current_fraction = 0.0
    if not durations or total <= 0:
        return {
            "eta_status": "CALIBRATING",
            "eta_seconds": None,
            "eta_low_seconds": None,
            "eta_high_seconds": None,
            "completed_unit_duration_samples": len(durations),
            "remaining_units": remaining_units,
        }
    typical = float(median(durations))
    low = float(sorted(durations)[max(0, int(len(durations) * 0.25) - 1)])
    high = float(sorted(durations)[min(len(durations) - 1, int(len(durations) * 0.75))])
    # The current unit is included in remaining_units; discount its completed fraction.
    effective_units = max(0.0, remaining_units - current_fraction)
    return {
        "eta_status": "ESTIMATED",
        "eta_seconds": round(effective_units * typical),
        "eta_low_seconds": round(effective_units * low),
        "eta_high_seconds": round(effective_units * high),
        "typical_unit_seconds": round(typical),
        "unit_seconds_p25": round(low),
        "unit_seconds_p75": round(high),
        "completed_unit_duration_samples": len(durations),
        "remaining_units": remaining_units,
    }


def _write_latest_report(run_id: str, report: dict[str, Any]) -> None:
    root = _run_dir(run_id) / "logs"
    path = root / "watchdog_latest.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    eta_seconds = report.get("eta_seconds")
    eta_low = report.get("eta_low_seconds")
    eta_high = report.get("eta_high_seconds")
    checked = _parse_timestamp(report.get("at")) or datetime.now(UTC)
    completion = (
        checked + timedelta(seconds=float(eta_seconds))
        if isinstance(eta_seconds, (int, float))
        else None
    )

    def duration(value: object) -> str:
        if not isinstance(value, (int, float)):
            return "校准中"
        minutes = max(0, round(float(value) / 60.0))
        hours, remainder = divmod(minutes, 60)
        return f"{hours}小时{remainder:02d}分"

    current_day = report.get("current_day")
    current_total = report.get("current_total_days")
    current_detail = (
        f"{current_day}/{current_total} 天"
        if current_day is not None and current_total is not None
        else "无"
    )
    markdown = [
        "# Phase 2 Daymet 监测报告",
        "",
        f"- 检查时间：{checked.astimezone(REPORT_TIMEZONE).strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- 状态：{report.get('state')}",
        f"- 总进度：{report.get('overall_percent')}%",
        f"- 已完成单元：{(report.get('summary') or {}).get('completed')}/{(report.get('summary') or {}).get('total')}",
        f"- 当前单元：{report.get('current_unit') or '无'}",
        f"- 当前单元进度：{current_detail}",
        f"- 预计剩余：{duration(eta_seconds)}（区间 {duration(eta_low)}–{duration(eta_high)}）",
        f"- 预计完成：{completion.astimezone(REPORT_TIMEZONE).strftime('%Y-%m-%d %H:%M:%S %Z') if completion else '校准中'}",
        f"- Worker 存活：{report.get('pid_running')}",
        f"- 最近错误：{report.get('last_error') or '无'}",
        "",
    ]
    markdown_path = root / "watchdog_latest.md"
    markdown_temporary = markdown_path.with_suffix(".md.tmp")
    rendered_markdown = "\n".join(markdown)
    markdown_temporary.write_text(rendered_markdown, encoding="utf-8-sig")
    os.replace(markdown_temporary, markdown_path)
    history_path = root / "watchdog_reports.md"
    with history_path.open("a", encoding="utf-8-sig") as stream:
        stream.write(rendered_markdown + "\n---\n\n")


def run_watchdog(
    run_id: str,
    *,
    interval_seconds: float,
    proxy: str | None,
    once: bool,
) -> int:
    run_dir = _run_dir(run_id)
    log_path = run_dir / "logs" / "watchdog.log"
    environment = _environment(proxy)
    _append_log(
        log_path,
        "watchdog_started",
        run_id=run_id,
        interval_seconds=interval_seconds,
        proxy_configured=bool(proxy),
        pid=os.getpid(),
    )

    while True:
        try:
            return_code, payload = _status(run_id, environment)
        except (OSError, subprocess.SubprocessError) as exc:
            _append_log(log_path, "status_error", error_type=type(exc).__name__)
            payload = None
            return_code = 1

        if payload is not None:
            report = {
                "at": datetime.now(UTC).isoformat(),
                "run_id": run_id,
                **_summary(payload),
                **_eta_report(run_id, payload),
            }
            _write_latest_report(run_id, report)
            _append_log(log_path, "status", return_code=return_code, **report)
            state = str(payload.get("state") or "")
            pid_running = bool(payload.get("pid_running"))
            if state == "COMPLETED":
                _append_log(log_path, "watchdog_finished", reason="task_completed")
                return 0
            if state in {"FAILED", "RUNNING", "STARTING"} and not pid_running:
                try:
                    action_code, action_payload = _invoke(run_id, "resume", environment)
                    _append_log(
                        log_path,
                        "resume_attempt",
                        return_code=action_code,
                        launched_pid=(action_payload or {}).get("launched_pid"),
                        action_state=(action_payload or {}).get("state"),
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    _append_log(log_path, "resume_error", error_type=type(exc).__name__)
            elif state == "CREATED":
                try:
                    action_code, action_payload = _invoke(run_id, "start", environment)
                    _append_log(
                        log_path,
                        "start_attempt",
                        return_code=action_code,
                        launched_pid=(action_payload or {}).get("launched_pid"),
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    _append_log(log_path, "start_error", error_type=type(exc).__name__)
        elif return_code != 0:
            _append_log(log_path, "status_unreadable", return_code=return_code)

        if once:
            return 0
        time.sleep(max(10.0, float(interval_seconds)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--interval-seconds", type=float, default=DEFAULT_INTERVAL_SECONDS)
    parser.add_argument(
        "--proxy",
        default=None,
        help="explicit HTTP(S) proxy for the child task, e.g. http://127.0.0.1:7890",
    )
    parser.add_argument("--once", action="store_true", help="perform one check and exit")
    args = parser.parse_args()
    raise SystemExit(
        run_watchdog(
            args.run_id,
            interval_seconds=args.interval_seconds,
            proxy=args.proxy,
            once=args.once,
        )
    )


if __name__ == "__main__":
    main()
